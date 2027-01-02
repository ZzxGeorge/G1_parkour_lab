"""CPU inference for Fusion and the 995D policies without Isaac Lab or motion data."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from instinct_rl.amp_features import AMP_POLICY_DIM, AMP_POLICY_TERMS, G1_JOINT_ORDER
from instinct_rl.composable_parkour.height_stage2 import STUDENT_DIM, STUDENT_SCHEMA
from instinct_rl.modules.mlp import MlpModel
from instinct_rl.modules.normalizer import EmpiricalNormalization


_HIDDEN = [256, 128, 128]


def _check_contract(state):
    if not isinstance(state, dict):
        raise ValueError("Expected a native G1 Stage 1A Runner checkpoint.")
    # CmdV4 saved its method and dataset but no joint table. Its environment
    # enforces G1_JOINT_ORDER and unit-scale position offsets at startup.
    if state.get("amp_method") == "g1_tienkung_lsgan_v1" and "fusion_method" not in state:
        if state.get("amp_dataset") not in (None, "mixed", "walkandrun"):
            raise ValueError("Unknown Stage 1A AMP dataset.")
        return
    if state.get("fusion_method") != "g1_amp_fusion_v1" or "amp_method" in state:
        raise ValueError("Use a G1 Fusion or CmdV4 AMP checkpoint, not a baseline or depth policy.")
    contract = state.get("fusion_contract")
    if not isinstance(contract, dict):
        raise ValueError("Missing Fusion checkpoint contract.")
    expected = {
        "action": "default+1.0*action", "dt": .02, "actions": len(G1_JOINT_ORDER),
        "joints": list(G1_JOINT_ORDER), "policy": AMP_POLICY_TERMS,
    }
    for key, value in expected.items():
        if contract.get(key) != value:
            raise ValueError(f"Incompatible Fusion checkpoint field: {key}")
    network = contract.get("network")
    if (not isinstance(network, dict) or network.get("actor_hidden_dims") != _HIDDEN
            or network.get("activation") != "elu" or network.get("mu_activation") is not None):
        raise ValueError("Expected the Fusion ELU actor with a linear output.")


def load_policy(path: Path) -> Callable[[np.ndarray], np.ndarray]:
    """Return the deterministic mean action for one raw 368-D policy observation."""
    return _load_actor(path, AMP_POLICY_DIM, _check_contract)


def _check_height_contract(state):
    # Match validate_student_checkpoint without importing the training algorithms
    # and their teacher-loading dependencies in the standalone player.
    # Compatible future stages can reuse this player. Check the actual schema,
    # Actor and RMS shapes instead of maintaining an allowlist of experiment names.
    if (not isinstance(state, dict) or state.get("student_obs_dim") != STUDENT_DIM
            or tuple(map(tuple, state.get("student_obs_schema", ()))) != STUDENT_SCHEMA):
        raise ValueError("Expected a Composable checkpoint with the 995D student schema.")


def load_height_policy(path: Path) -> Callable[[np.ndarray], np.ndarray]:
    """Use only the current Actor and RMS. Frozen teachers are for training only."""
    return _load_actor(path, STUDENT_DIM, _check_height_contract)


def height_actor(state):
    """Batched inference for paired Isaac evaluation with the same weights as the player."""
    _check_height_contract(state)
    return _frozen_actor(state, STUDENT_DIM)


def _frozen_actor(state, obs_dim):
    """Both routes use the same ELU MLP, linear action head and policy RMS."""
    model = state.get("model_state_dict")
    stats = state.get("policy_normalizer_state_dict")
    if not isinstance(model, dict) or not isinstance(stats, dict):
        raise ValueError("Checkpoint requires model_state_dict and policy_normalizer_state_dict.")

    # Mirror ActorCritic.act_inference. Discard critic, exploration noise, D
    # and optimizer tensors when this function returns. Never update the RMS.
    actor = MlpModel(obs_dim, _HIDDEN, len(G1_JOINT_ORDER), torch.nn.ELU).model
    normalizer = EmpiricalNormalization(obs_dim)
    weights = {k.removeprefix("actor."): v for k, v in model.items() if k.startswith("actor.")}
    try:
        actor.load_state_dict(weights, strict=True)
        normalizer.load_state_dict(stats, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Incompatible {obs_dim}-to-29 actor or policy normalizer: {exc}") from exc
    if not all(torch.isfinite(v).all() for v in (*actor.parameters(), *normalizer.buffers())):
        raise ValueError("Non-finite actor weights or normalization statistics.")
    if (normalizer.std < 0).any():
        raise ValueError("Negative policy normalization standard deviation.")
    return torch.nn.Sequential(normalizer, actor).requires_grad_(False).eval()


def _load_actor(path, obs_dim, check_contract):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Missing policy checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    check_contract(state)
    policy = _frozen_actor(state, obs_dim)

    @torch.inference_mode()
    def predict(observation: np.ndarray) -> np.ndarray:
        raw = np.array(observation, dtype=np.float32, copy=True, order="C")
        if raw.shape != (obs_dim,) or not np.isfinite(raw).all():
            raise ValueError(f"Expected one finite observation of shape ({obs_dim},).")
        action = policy(torch.from_numpy(raw)[None])[0].numpy()
        if not np.isfinite(action).all():
            raise ValueError("Policy returned a non-finite joint action.")
        return action

    # Keep legacy player limits for older policies, including V3.1 comparisons.
    if state.get("stage2m1_version") == 1 or state.get("stage3m1_version") == 1 or any(
        state.get(f"stage3_{version}_version") == 1 for version in ("v32", "v321", "v33a1", "v33b", "v33c2")
    ):
        predict.max_forward = 1.2
    return predict
