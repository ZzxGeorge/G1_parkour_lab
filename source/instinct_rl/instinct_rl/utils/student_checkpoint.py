"""Transfer a distilled actor and its encoders, leaving critic/optimizer fresh."""

from copy import deepcopy
from pathlib import Path

import torch
import yaml


def _legacy_schema(path):
    agent_path = path.parent / "params" / "agent.yaml"
    if not path.is_file() or not agent_path.is_file():
        raise FileNotFoundError(f"Need an exact student checkpoint and its params/agent.yaml: {path}")
    # BaseLoader reads Isaac's Python-tagged YAML as data without constructing objects.
    config = yaml.load(agent_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    schema = config.get("algorithm", {}).get("student_obs_schema")
    if schema is None:
        raise ValueError(f"Missing algorithm.student_obs_schema in {agent_path}")
    return schema, agent_path


def initialize_student(actor_critic, policy_normalizer, checkpoint_path, expected_schema, *, schema_validator=None):
    path = Path(checkpoint_path).expanduser()
    if schema_validator is None:
        schema, schema_path = _legacy_schema(path)
        checkpoint = None
    else:
        # Composable Stage 2 carries its own version and ordered term layout.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        schema_validator(checkpoint)
        schema, schema_path = checkpoint["student_obs_schema"], path
    # YAML BaseLoader produces string dimensions; Hydra can also convert tuples to lists.
    # Normalize both sides so container type does not cause a false mismatch.
    try:
        source_schema = [(name, int(dim)) for name, dim in schema]
        target_schema = [(name, int(dim)) for name, dim in expected_schema]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid student observation schema. Source ({schema_path}): {schema!r}; "
            f"target PPO: {expected_schema!r}"
        ) from exc
    if source_schema != target_schema:
        raise ValueError(
            "Student observation order/history differs from the target PPO task.\n"
            f"Source ({schema_path}, {sum(dim for _, dim in source_schema)}D): {source_schema}\n"
            f"Target PPO ({sum(dim for _, dim in target_schema)}D): {target_schema}"
        )
    if checkpoint is None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]
    actor = {key.removeprefix("actor."): value for key, value in state.items()
             if key.startswith("actor.")}
    encoder = {key.removeprefix("encoders."): value for key, value in state.items()
               if key.startswith("encoders.")}
    target_encoder = getattr(actor_critic, "encoders", None)
    if encoder and target_encoder is None:
        raise ValueError("Student checkpoint has actor encoders but the target policy has none.")
    norm = checkpoint.get("policy_normalizer_state_dict")
    if policy_normalizer is None or norm is None:
        raise ValueError("Distilled actor transfer requires its policy normalizer statistics.")
    # Validate every component before mutating any live module.
    deepcopy(actor_critic.actor).load_state_dict(actor, strict=True)
    if target_encoder is not None:
        deepcopy(target_encoder).load_state_dict(encoder, strict=True)
    deepcopy(policy_normalizer).load_state_dict(norm, strict=True)
    target_mask = policy_normalizer.state_dict().get("_normalize_mask")
    if target_mask is not None and not torch.equal(target_mask.cpu(), norm["_normalize_mask"].cpu()):
        raise ValueError("Student normalizer passthrough mask differs from the target policy.")
    if not all(torch.isfinite(value).all() for value in [*actor.values(), *encoder.values(), *norm.values()]):
        raise ValueError("Student checkpoint contains non-finite actor, encoder or normalizer tensors.")
    actor_critic.actor.load_state_dict(actor, strict=True)
    if target_encoder is not None:
        target_encoder.load_state_dict(encoder, strict=True)
    policy_normalizer.load_state_dict(norm, strict=True)
    policy_normalizer.eval()
    return str(path.resolve())
