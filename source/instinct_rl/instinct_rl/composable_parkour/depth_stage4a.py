"""Stage 4A tensor contracts and standalone deployment. No simulator or teachers needed for inference."""

import hashlib
import io
import json
from pathlib import Path

import torch
from torch import nn

from instinct_rl.amp_features import G1_JOINT_ORDER
from instinct_rl.modules.conv2d import Conv2dHeadModel
from instinct_rl.modules.mlp import MlpModel
from instinct_rl.modules.normalizer import EmpiricalNormalization, EmpiricalNormalizationWithPassthrough
from .height_stage2 import STUDENT_DIM, STUDENT_SCHEMA

EXPERIMENT = "g1_composable_stage4a_depth_dagger_6612d"
EXPERIMENT_4A1 = "g1_composable_stage4a1_depth_dagger_6612d"
DEFAULT_TEACHER = ("logs/instinct_rl/g1_composable_stage3_v33c2_ppo_995d/"
                   "20261229_192738_Stage3V33C2_995D_finetune/model_3000.pt")
DEPTH_SHAPE = (4, 32, 48)
DEPTH_SCHEMA = STUDENT_SCHEMA[1:] + (("depth_image", 4 * 32 * 48),)
PROPRIO_DIM = sum(size for _, size in STUDENT_SCHEMA[1:])
DEPTH_DIM = PROPRIO_DIM + DEPTH_SCHEMA[-1][1]
HIDDEN = [256, 128, 128]


def _submodule(state, prefix):
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


class FrozenC2:
    """Only materialize the tensors used by the 995D deterministic policy, even from a full PPO save."""

    def __init__(self, spec, device):
        path = Path(spec.checkpoint).expanduser().resolve()
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (state.get("stage3_v33c2_version") != 1 or state.get("student_obs_dim") != STUDENT_DIM
                or tuple(map(tuple, state.get("student_obs_schema", ()))) != STUDENT_SCHEMA):
            raise ValueError("Stage 4A requires a V3.3-C.2 checkpoint with the native 995D observation order.")
        self.actor = MlpModel(STUDENT_DIM, HIDDEN, 29, nn.ELU).model
        self.normalizer = EmpiricalNormalization(STUDENT_DIM)
        self.actor.load_state_dict(_submodule(state["model_state_dict"], "actor."))
        self.normalizer.load_state_dict(state["policy_normalizer_state_dict"])
        # Identify the label generator independently of filenames and unrelated PPO/AMP state.
        digest = hashlib.sha256()
        for model in (self.actor, self.normalizer):
            for value in model.state_dict().values():
                digest.update(value.contiguous().numpy().tobytes())
            model.to(device).requires_grad_(False).eval()
        self.source = {"checkpoint": str(path), "iter": int(state["iter"]), "actor_rms_sha256": digest.hexdigest()}
        print(f"[Stage4A] Frozen C.2 teacher {path} actor+rms={digest.hexdigest()[:12]}")

    def configure_action_order(self, joint_names):
        if tuple(joint_names) != G1_JOINT_ORDER:
            raise ValueError("Stage 4A and its C.2 teacher require G1 Rev10 action order.")

    @torch.no_grad()
    def act(self, raw_obs):
        return self.actor(self.normalizer(raw_obs))


def deployment_metadata(camera):
    return dict(camera, stage4a_version=1, obs_schema=DEPTH_SCHEMA, depth_shape=DEPTH_SHAPE,
                depth_units="optical_z_m", invalid_depth="far", depth_scaling="(z-near)/(far-near)",
                history_order="oldest_first_per_term", actor_input=["normalized_cmd_proprio468", "depth_latent64"],
                action_joints=list(G1_JOINT_ORDER), action_scale=1.0, action_offset="default_joint_pos",
                control_dt_s=0.02, rms_epsilon=0.01)


def student_metadata(state):
    metadata = state.get("stage4a", {})
    if (metadata.get("stage4a_version") != 1 or tuple(map(tuple, metadata["obs_schema"])) != DEPTH_SCHEMA
            or tuple(metadata["action_joints"]) != G1_JOINT_ORDER):
        raise ValueError("Expected a Stage 4A 6612D student checkpoint.")
    return metadata


def apply_camera_settings(cfg, metadata):
    """Bind the original sampling grid and delays before gym.make, including the short-tap ablation."""
    cfg.depth_taps = tuple(metadata["depth_taps"])
    cfg.depth_camera.calibration_file = None
    for key, value in metadata["depth_camera"].items():
        setattr(cfg.depth_camera, key, tuple(value) if isinstance(value, list) else value)
    for key in ("depth_update_period_s", "depth_near_m", "depth_far_m", "depth_noise_std_m", "depth_dropout_prob"):
        setattr(cfg, key, metadata[key])


class DepthStudent(nn.Module):
    """Reconstruct just the training ParallelLayer's depth block, actor, and 468D RMS."""

    def __init__(self, state, metadata):
        super().__init__()
        weights = state["model_state_dict"]
        rms = EmpiricalNormalizationWithPassthrough(DEPTH_DIM, [(PROPRIO_DIM, DEPTH_DIM)],
                                                   eps=metadata["rms_epsilon"])
        rms.load_state_dict(state["policy_normalizer_state_dict"])
        if not torch.equal(rms._normalize_mask, torch.arange(DEPTH_DIM) < PROPRIO_DIM):
            raise ValueError("Expected normalization of the first 468 inputs only.")
        self.register_buffer("mean", rms.emp_norm._mean)
        self.register_buffer("scale", rms.emp_norm._std + rms.emp_norm.eps)
        self.depth = Conv2dHeadModel(DEPTH_SHAPE, [16, 32, 64], [3]*3, [2]*3, [64],
                                    paddings=[1]*3, nonlinearity=nn.ELU)
        self.depth.load_state_dict(_submodule(weights, "encoders._parallel_blocks.depth."))
        self.actor = MlpModel(PROPRIO_DIM + 64, HIDDEN, 29, nn.ELU).model
        self.actor.load_state_dict(_submodule(weights, "actor."))

    def forward(self, obs):
        proprio = (obs[:, :PROPRIO_DIM] - self.mean) / self.scale
        features = self.depth(obs[:, PROPRIO_DIM:].reshape(-1, *DEPTH_SHAPE))
        return self.actor(torch.cat((proprio, features), dim=1))


def load_student(path, device="cpu"):
    """Return a deterministic raw-obs -> joint offsets module plus its camera and control contract."""
    path = Path(path).expanduser()
    if path.suffix == ".jit":
        extra = {"stage4a.json": ""}
        with path.open("rb") as stream:
            actor = torch.jit.load(stream, map_location=device, _extra_files=extra)
        return actor.eval(), student_metadata({"stage4a": json.loads(extra["stage4a.json"])})
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    metadata = student_metadata(state)
    return DepthStudent(state, metadata).to(device).eval().requires_grad_(False), metadata


@torch.no_grad()
def export_student(checkpoint, destination):
    """Embed deployment parameters in TorchScript and also write a human-readable sidecar."""
    destination = Path(destination)
    if destination.suffix != ".jit":
        raise ValueError("Use a .jit destination for the standalone Stage 4A policy.")
    policy, metadata = load_student(checkpoint)
    raw = torch.rand(5, DEPTH_DIM, generator=torch.Generator().manual_seed(42))
    traced = torch.jit.freeze(torch.jit.trace(policy, raw[:1]).eval())
    metadata_json = json.dumps(metadata, indent=2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as stream:
        torch.jit.save(traced, stream, _extra_files={"stage4a.json": metadata_json})
    restored, _ = load_student(destination)
    expected, actual = policy(raw), restored(raw)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    destination.with_suffix(".json").write_text(metadata_json, encoding="utf-8")
    return (actual - expected).abs().max().item()


@torch.no_grad()
def export_student_onnx(checkpoint, destination):
    """Export the same 6612D student as Play, including RMS and the four-frame CNN."""
    import onnx

    policy, metadata = load_student(checkpoint)
    raw = torch.rand(5, DEPTH_DIM, generator=torch.Generator().manual_seed(42))
    stream = io.BytesIO()
    torch.onnx.export(
        policy, raw[:1], stream, opset_version=17, dynamo=False,
        input_names=["obs"], output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
    )
    model = onnx.load_model_from_string(stream.getvalue())
    onnx.checker.check_model(model)
    # The base training environment includes onnx, but may not have ONNX Runtime.
    try:
        import onnxruntime as ort
    except ImportError:
        from onnx.reference import ReferenceEvaluator

        session = ReferenceEvaluator(model)
    else:
        session = ort.InferenceSession(stream.getvalue(), providers=["CPUExecutionProvider"])
    actual = torch.from_numpy(session.run(None, {"obs": raw.numpy()})[0])
    expected = policy(raw)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(stream.getvalue())
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return (actual - expected).abs().max().item()
