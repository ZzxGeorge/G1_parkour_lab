"""Check G1 task rewards against a trusted local TienKung-Lab checkout (e09a70b).

Run python -B -m scripts.tools.compare_tienkung_rewards PATH_TO_TIENKUNG_LAB.
Compare 24 corresponding terms on synthetic CPU tensors. Report the G1 changes
separately from the unchanged calculations. Exclude the three gait clock terms
and the G1-only foot clearance bonus.
Isaac Lab's config types, math and standard reward terms are stand-ins. Simulation,
sensor sampling and the separate AMP style reward are outside this check.
"""

from __future__ import annotations

import argparse
import ast
from functools import partial
from pathlib import Path
import re
import runpy
from types import SimpleNamespace as NS

import torch


SOURCE = Path(__file__).resolve().parents[2] / "source"
LOCO = SOURCE / "instinctlab/instinctlab/tasks/locomotion"
JOINTS = runpy.run_path(str(SOURCE / "instinct_rl/instinct_rl/amp_features.py"))["G1_JOINT_ORDER"]
BODIES = ["pelvis", *("torso_link" if j == "waist_pitch_joint" else j.replace("_joint", "_link") for j in JOINTS)]
FEET = [BODIES.index(f"{side}_ankle_roll_link") for side in ("left", "right")]

G1_INPUTS = {
    "undesired_contacts", "body_orientation_l2", "feet_too_near", "feet_y_distance",
    "joint_deviation_hip", "joint_deviation_arms", "joint_deviation_legs",
}
G1_WEIGHTS = {"ankle_torque", "hip_roll_action", "hip_yaw_action", "joint_deviation_arms", "joint_deviation_legs"}


def tk_name(name):
    if not name.startswith(("left_", "right_")):
        return name
    side, rest = name.split("_", 1)
    part, kind = rest.rsplit("_", 1)
    if part in ("knee", "elbow"):
        part += "_pitch"
    return f"{part}_{side[0]}_{kind}"


def entity(name, joint_names=None, body_names=None, preserve_order=False, reference=False):
    def ids(patterns, labels):
        if not patterns:
            return slice(None)
        matches = []
        if isinstance(patterns, str):
            patterns = [patterns]
        labels = [tk_name(label) for label in labels] if reference else labels
        for pattern in patterns:
            group = [i for i, label in enumerate(labels) if re.fullmatch(pattern, label)]
            if not group:
                raise ValueError(f"Unmatched entity pattern {pattern}")
            matches.extend(group)
        return matches if preserve_order else sorted(matches)

    return NS(name=name, joint_ids=ids(joint_names, JOINTS), body_ids=ids(body_names, BODIES))


def definitions(path, names=None, **symbols):
    """Select definitions without importing the package or starting Kit."""
    tree = ast.parse(path.read_bytes())
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                 and (names is None or node.name in names)]
    exec(compile(tree, str(path), "exec"), symbols)
    return NS(**symbols)


def rotate(q, v):
    w, u = q[:, :1], q[:, 1:]
    return (2 * w.square() - 1) * v + 2 * (w * torch.linalg.cross(u, v) + u * (u * v).sum(-1, keepdim=True))


def conjugate(q):
    return torch.cat((q[:, :1], -q[:, 1:]), dim=-1)


def yaw_quat(q):
    w, x, y, z = q.unbind(-1)
    half = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) * .5
    return torch.stack((half.cos(), x * 0, y * 0, half.sin()), dim=-1)


def limits(env):
    data = env.robot.data
    lo, hi = data.soft_joint_pos_limits.unbind(-1)
    return ((lo - data.joint_pos).relu() + (data.joint_pos - hi).relu()).sum(-1)


def g1_config(clearance=None):
    def contacts(env, sensor_cfg, threshold):
        history = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history
        return (history[:, :, sensor_cfg.body_ids].norm(dim=-1).amax(1) > threshold).sum(-1)

    isaac = NS(
        lin_vel_z_l2=lambda env: env.robot.data.root_lin_vel_b[:, 2].square(),
        ang_vel_xy_l2=lambda env: env.robot.data.root_ang_vel_b[:, :2].square().sum(-1),
        flat_orientation_l2=lambda env: env.robot.data.projected_gravity_b[:, :2].square().sum(-1),
        joint_acc_l2=lambda env: env.robot.data.joint_acc.square().sum(-1),
        joint_torques_l2=lambda env, asset_cfg: env.robot.data.applied_torque[:, asset_cfg.joint_ids].square().sum(-1),
        joint_pos_limits=limits, undesired_contacts=contacts,
    )
    amp = NS(**runpy.run_path(str(LOCO / "mdp/amp_rewards.py")))
    local = definitions(LOCO / "config/g1/omni_loco_amp_env_cfg.py",
                        {"_feet", "_joints", "_idle", "G1OmniLocoAmpRewardsCfg"},
                        locomotion_mdp=NS(foot_clearance_reward=clearance),
                        mdp=isaac, SceneEntityCfg=entity, amp_rewards=amp, configclass=lambda cls: cls, RewTerm=NS)
    return local.G1OmniLocoAmpRewardsCfg


def upstream_config(root):
    math = NS(quat_apply=rotate, quat_conjugate=conjugate, yaw_quat=yaw_quat,
              quat_rotate_inverse=lambda q, v: rotate(conjugate(q), v))
    ref_entity = partial(entity, reference=True)
    ref = definitions(root / "legged_lab/mdp/rewards.py", torch=torch, math_utils=math, SceneEntityCfg=ref_entity)
    ref.joint_pos_limits = limits  # Both projects import Isaac Lab's soft-limit penalty.
    types = dict(configclass=lambda cls: cls, RewTerm=NS)
    upstream = definitions(root / "legged_lab/envs/tienkung/walk_cfg.py", {"LiteRewardCfg"},
                           mdp=ref, SceneEntityCfg=ref_entity, **types)
    return upstream.LiteRewardCfg


class Scene(dict):
    pass


def fixture(n=256):
    def rand(width):
        return torch.randn(n, width)

    quat = torch.nn.functional.normalize(torch.randn(n, len(BODIES), 4), dim=-1)
    q = quat[:, 0]
    gravity = torch.tensor([0., 0., -1.]).expand(n, 3)
    forward = rotate(q, torch.tensor([1., 0., 0.]).expand(n, 3))
    v, w = rand(3), rand(3)
    robot = NS(data=NS(
        root_quat_w=q, root_link_quat_w=q, body_quat_w=quat, root_link_pos_w=rand(3),
        body_pos_w=torch.randn(n, len(BODIES), 3) * .08, body_lin_vel_w=torch.randn(n, len(BODIES), 3),
        root_lin_vel_w=v, root_ang_vel_w=w, heading_w=torch.atan2(forward[:, 1], forward[:, 0]),
        root_lin_vel_b=rotate(conjugate(q), v), root_ang_vel_b=rotate(conjugate(q), w),
        GRAVITY_VEC_W=gravity, projected_gravity_b=rotate(conjugate(q), gravity),
        joint_pos=rand(29), default_joint_pos=rand(29), joint_vel=rand(29), joint_acc=rand(29) * 100,
        applied_torque=rand(29) * 10, soft_joint_pos_limits=torch.tensor([-1., 1.]).expand(n, 29, 2),
    ))
    history = torch.randn(n, 3, len(BODIES), 3) * .45
    history[::3, 0, FEET[0], 2] *= 2000
    sensor = NS(data=NS(net_forces_w_history=history, net_forces_w=history[:, 0]))
    scene = Scene(robot=robot)
    scene.sensors = dict(contact_sensor=sensor, contact_forces=sensor)
    command, action, prev = rand(3), rand(29), rand(29)
    command[::4] = 0
    command[1::4, 1] = .1
    action[::11] *= 150
    steps = torch.arange(1, n + 1)
    first, timeout, terminated = steps % 7 == 0, steps % 11 == 0, steps % 5 == 0
    # TienKung's circular buffer fills all history slots with the first action.
    buffer = torch.stack((torch.where(first[:, None], action, prev), action), dim=1)
    return NS(
        scene=scene, robot=robot, command_generator=NS(command=command),
        command_manager=NS(get_command={"base_velocity": command}.__getitem__),
        action_manager=NS(action=action, prev_action=prev), amp_first_action=first,
        action=action.clamp(-100, 100), action_buffer=NS(_circular_buffer=NS(buffer=buffer)),
        reset_buf=terminated | timeout, time_out_buf=timeout, reset_terminated=terminated, reset_time_outs=timeout,
        left_leg_ids=[JOINTS.index(f"left_hip_{axis}_joint") for axis in ("roll", "pitch", "yaw")],
        right_leg_ids=[JOINTS.index(f"right_hip_{axis}_joint") for axis in ("roll", "pitch", "yaw")],
        ankle_joint_ids=[i for i, j in enumerate(JOINTS) if "ankle" in j], feet_body_ids=FEET,
    )


def compare(root):
    torch.set_num_threads(1)
    torch.manual_seed(123)
    env = fixture()
    expected, actual = ({k: v for k, v in vars(cfg).items() if isinstance(v, NS)}
                        for cfg in (upstream_config(root), g1_config()))
    for name in ("gait_feet_frc_perio", "gait_feet_spd_perio", "gait_feet_frc_support_perio"):
        expected.pop(name)
    actual.pop("foot_clearance_reward")
    if len(expected) != 24 or expected.keys() != actual.keys():
        raise ValueError(f"Unexpected shared terms, difference {expected.keys() ^ actual.keys()}")
    print("term                           TK weight  G1 weight    raw max diff    G1 change")
    for name, term in expected.items():
        if (actual[name].weight != term.weight) != (name in G1_WEIGHTS):
            raise ValueError(f"Unexpected weight comparison for {name}")
        pair = [t.func(env, **getattr(t, "params", {})).float() for t in (term, actual[name])]
        if any(t.shape != (len(env.action),) or not torch.isfinite(t).all() or t.min() == t.max() for t in pair):
            raise ValueError(f"{name} requires a finite, nonconstant sample for each environment")
        if name not in G1_INPUTS:
            torch.testing.assert_close(*pair, atol=2e-6, rtol=1e-5, msg=lambda msg: f"{name}: {msg}")
        changed = [label for label, keys in (("input/formula", G1_INPUTS), ("weight", G1_WEIGHTS)) if name in keys]
        print(f"{name:30s} {term.weight:9g} {actual[name].weight:10g} {(pair[0] - pair[1]).abs().max():15.8g}"
              f"    {', '.join(changed) or '-'}")
    print(f"PASS: {len(expected)} terms, {len(expected) - len(G1_INPUTS)} matching raw calculations, "
          f"{len(env.action)} synthetic states (Isaac Lab stubs)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Trusted TienKung-Lab source directory")
    compare(parser.parse_args().root)
