"""Isolated G1 tracking teachers for vendored climb and low-step motions.

Climb58 is the Stage II obstacle teacher. These tasks use the same pelvis-root
G1, 29-DoF action contract and privileged observation layout as the original
speed-vault teacher; the original speed-vault task remains available separately.
"""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from . import perceptive_vault_cfg as vault
from instinctlab.tasks.shadowing.beyondmimic.config.g1 import beyondmimic_vault_cfg as vault_motion


PARKOUR_DIR = Path(vault_motion.MOTION_DIR).parent / "parkour"
CLIMB_DIR = PARKOUR_DIR / "climb_58"
STEP_DIR = PARKOUR_DIR / "low_step"
CLIMB76_DIR = PARKOUR_DIR / "low_climb_76"
CLIMB_FILE = "climb_58_clip_02_retargeted.npz"  # 6.05 s, right leg leads onto the box.
CLIMB_SELECTION_FILE = "climb_58_clip_02_motion_selection.yaml"
CLIMB_FILES = (CLIMB_FILE,)
STEP_FILE = "forward_walk0.8s_step0s_retargeted.npz"
CLIMB76_FILE = "forward_walk0.9s_step0.7s_retargeted.npz"
SECOND_BOX_PRIM_EXPR = "/World/envs/env_.*/VaultBoxSecondary"


def _reference(folder: Path, selection: str):
    motion = vault_motion.VaultMotionCfg().replace(
        path=str(folder),
        filtered_motion_selection_filepath=str(folder / selection),
        motion_start_from_middle_range=[0.0, 0.0],
    )
    return vault.VAULT_MOTION_REFERENCE_CFG.replace(
        motion_buffers={vault_motion.MOTION_NAME: motion}
    )


CLIMB_REFERENCE = _reference(CLIMB_DIR, CLIMB_SELECTION_FILE)
STEP_REFERENCE = _reference(STEP_DIR, "low_step_motion_selection.yaml")
CLIMB76_REFERENCE = _reference(CLIMB76_DIR, "low_climb_76_motion_selection.yaml")


def _box_metadata(folder: Path, names: tuple[str, ...], obstacle_index: int = 0):
    result = {}
    for name in names:
        with np.load(folder / name) as motion:
            if obstacle_index == 0:
                result[name] = tuple(
                    tuple(float(v) for v in motion[key])
                    for key in ("obstacle_pos", "obstacle_quat", "obstacle_size")
                )
            else:
                result[name] = tuple(
                    tuple(float(v) for v in motion[key][obstacle_index])
                    for key in ("obstacle_positions", "obstacle_quats", "obstacle_sizes")
                )
    sizes = {value[2] for value in result.values()}
    if len(sizes) != 1:
        raise ValueError("All clips in a task must use the same cuboid dimensions")
    return result


CLIMB_BOXES = _box_metadata(CLIMB_DIR, CLIMB_FILES)
STEP_BOXES = _box_metadata(STEP_DIR, (STEP_FILE,))
CLIMB76_BOXES = _box_metadata(CLIMB76_DIR, (CLIMB76_FILE,))
CLIMB76_SECOND_BOXES = _box_metadata(CLIMB76_DIR, (CLIMB76_FILE,), obstacle_index=1)


def _box_cfg(metadata: dict, debug_vis: bool, *, reference: bool = False, secondary: bool = False) -> RigidObjectCfg:
    pos, quat, size = next(iter(metadata.values()))
    prim_name = ("ReferenceBox" if reference else "VaultBox") + ("Secondary" if secondary else "")
    color = (0.95, 0.55, 0.1) if reference else (0.0, 0.6, 0.9) if debug_vis else (0.3, 0.3, 0.3)
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        spawn=sim_utils.MeshCuboidCfg(
            size=size,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=not reference),
            physics_material=sim_utils.RigidBodyMaterialCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=quat),
    )


def _visual_reference_box_cfg(metadata: dict, offset: tuple[float, float, float]) -> AssetBaseCfg:
    """Spawn the playback reference box as geometry, without a PhysX rigid body."""
    pos, quat, size = next(iter(metadata.values()))
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/ReferenceBox",
        spawn=sim_utils.MeshCuboidCfg(
            size=size,
            rigid_props=None,
            collision_props=None,
            physics_material=None,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.55, 0.1)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=tuple(float(p + o) for p, o in zip(pos, offset)),
            rot=quat,
        ),
    )


def reset_parkour_box_by_motion(
    env,
    env_ids: torch.Tensor,
    boxes: dict,
    secondary_boxes: dict | None = None,
    reference_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    motion_ref_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("vault_box"),
):
    """Place the original or mirrored obstacle for the selected motion clip."""
    motion_buffer = env.scene[motion_ref_cfg.name].motion_buffers[vault_motion.MOTION_NAME]
    assigned_ids = motion_buffer.env_ids_to_assigned_ids(env_ids).to(motion_buffer.buffer_device)
    motion_ids = motion_buffer._assigned_env_motion_selection[assigned_ids].detach().cpu().tolist()
    motion_files = [Path(motion_buffer._all_motion_files[i]).name for i in motion_ids]
    def place(scene_name: str, metadata: dict, *, visual_reference: bool = False):
        box = env.scene[scene_name]
        poses = torch.tensor(
            [metadata[name][0] + metadata[name][1] for name in motion_files],
            dtype=box.data.default_root_state.dtype,
            device=env.device,
        )
        poses[:, :3] += env.scene.env_origins[env_ids]
        if visual_reference:
            poses[:, :3] += torch.tensor(reference_offset, dtype=poses.dtype, device=env.device)
        box.write_root_pose_to_sim(poses, env_ids=env_ids)
        box.write_root_velocity_to_sim(
            torch.zeros((len(env_ids), 6), dtype=poses.dtype, device=env.device), env_ids=env_ids
        )

    place(asset_cfg.name, boxes)
    if secondary_boxes is not None:
        place("vault_box_secondary", secondary_boxes)
    if "reference_box" in env.scene.rigid_objects:
        place("reference_box", boxes, visual_reference=True)
    if secondary_boxes is not None and "reference_box_secondary" in env.scene.rigid_objects:
        place("reference_box_secondary", secondary_boxes, visual_reference=True)


def _apply_parkour(
    env_cfg, boxes: dict, *, debug_vis: bool, secondary_boxes: dict | None = None,
    episode_length_s: float = 13.0,
):
    env_cfg.scene.vault_box = _box_cfg(boxes, debug_vis)
    if secondary_boxes is not None:
        env_cfg.scene.vault_box_secondary = _box_cfg(secondary_boxes, debug_vis, secondary=True)
        # Anchor both expressions so VaultBox does not also match VaultBoxSecondary.
        env_cfg.scene.height_scanner.mesh_prim_paths = [
            "/World/ground",
            vault.MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr=f"{vault.VAULT_BOX_PRIM_EXPR}$",
                track_mesh_transforms=True,
            ),
            vault.MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr=f"{SECOND_BOX_PRIM_EXPR}$",
                track_mesh_transforms=True,
            ),
        ]
    if debug_vis:
        # The reference robot is translated for side-by-side playback. Show its
        # obstacle at the same offset, without adding a second collider.
        env_cfg.scene.reference_box = _box_cfg(boxes, debug_vis, reference=True)
        if secondary_boxes is not None:
            env_cfg.scene.reference_box_secondary = _box_cfg(
                secondary_boxes, debug_vis, reference=True, secondary=True
            )
    env_cfg.events.reset_vault_box = EventTermCfg(
        func=reset_parkour_box_by_motion,
        mode="reset",
        params={
            "boxes": boxes,
            "secondary_boxes": secondary_boxes,
            "reference_offset": tuple(env_cfg.scene.motion_reference.visualizing_robot_offset)
            if debug_vis else (0.0, 0.0, 0.0),
        },
    )
    # The longest climb reference is 12.1 seconds at 60 Hz.
    if not debug_vis:
        env_cfg.episode_length_s = episode_length_s


@configclass
class G1ParkourClimb58EnvCfg(vault.G1PerceptiveVaultEnvCfg):
    scene: vault.perceptual_cfg.PerceptiveShadowingSceneCfg = vault.perceptual_cfg.PerceptiveShadowingSceneCfg(
        num_envs=4096,
        env_spacing=vault.VAULT_ENV_SPACING,
        robot=vault.G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
        motion_reference=CLIMB_REFERENCE,
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour(self, CLIMB_BOXES, debug_vis=False)
        self.run_name = "g1ParkourClimb58Teacher"


@configclass
class G1ParkourClimb58EnvCfg_PLAY(vault.G1PerceptiveVaultEnvCfg_PLAY):
    scene: vault.perceptual_cfg.PerceptiveShadowingSceneCfg = vault.perceptual_cfg.PerceptiveShadowingSceneCfg(
        num_envs=1,
        env_spacing=vault.VAULT_ENV_SPACING,
        robot=vault.G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
        robot_reference=vault.G1_REFERENCE_CFG.replace(prim_path="{ENV_REGEX_NS}/RobotReference"),
        motion_reference=CLIMB_REFERENCE.replace(debug_vis=True),
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour(self, CLIMB_BOXES, debug_vis=True)
        # This clip has one fixed obstacle pose. Keep the orange reference box
        # visible, but do not add a second rigid body to the physics scene.
        self.scene.reference_box = _visual_reference_box_cfg(
            CLIMB_BOXES, tuple(self.scene.motion_reference.visualizing_robot_offset)
        )
        self.run_name = "g1ParkourClimb58Teacher"


@configclass
class G1ParkourLowStepEnvCfg(vault.G1PerceptiveVaultEnvCfg):
    scene: vault.perceptual_cfg.PerceptiveShadowingSceneCfg = vault.perceptual_cfg.PerceptiveShadowingSceneCfg(
        num_envs=4096,
        env_spacing=vault.VAULT_ENV_SPACING,
        robot=vault.G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
        motion_reference=STEP_REFERENCE,
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour(self, STEP_BOXES, debug_vis=False)
        self.run_name = "g1ParkourLowStepTeacher"


@configclass
class G1ParkourLowStepEnvCfg_PLAY(vault.G1PerceptiveVaultEnvCfg_PLAY):
    scene: vault.perceptual_cfg.PerceptiveShadowingSceneCfg = vault.perceptual_cfg.PerceptiveShadowingSceneCfg(
        num_envs=1,
        env_spacing=vault.VAULT_ENV_SPACING,
        robot=vault.G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
        robot_reference=vault.G1_REFERENCE_CFG.replace(prim_path="{ENV_REGEX_NS}/RobotReference"),
        motion_reference=STEP_REFERENCE.replace(debug_vis=True),
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour(self, STEP_BOXES, debug_vis=True)
        self.run_name = "g1ParkourLowStepTeacher"


@configclass
class G1ParkourLowClimb76EnvCfg(vault.G1PerceptiveVaultEnvCfg):
    scene: vault.perceptual_cfg.PerceptiveShadowingSceneCfg = vault.perceptual_cfg.PerceptiveShadowingSceneCfg(
        num_envs=4096,
        env_spacing=vault.VAULT_ENV_SPACING,
        robot=vault.G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
        motion_reference=CLIMB76_REFERENCE,
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour(
            self, CLIMB76_BOXES, debug_vis=False,
            secondary_boxes=CLIMB76_SECOND_BOXES, episode_length_s=16.0,
        )
        self.run_name = "g1ParkourLowClimb76Teacher"


@configclass
class G1ParkourLowClimb76EnvCfg_PLAY(vault.G1PerceptiveVaultEnvCfg_PLAY):
    scene: vault.perceptual_cfg.PerceptiveShadowingSceneCfg = vault.perceptual_cfg.PerceptiveShadowingSceneCfg(
        num_envs=1,
        env_spacing=vault.VAULT_ENV_SPACING,
        robot=vault.G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
        robot_reference=vault.G1_REFERENCE_CFG.replace(prim_path="{ENV_REGEX_NS}/RobotReference"),
        # Keep the reference robot clear of the controlled robot's first box.
        motion_reference=CLIMB76_REFERENCE.replace(
            debug_vis=True, visualizing_robot_offset=(4.0, 0.0, 0.0)
        ),
    )

    def __post_init__(self):
        super().__post_init__()
        _apply_parkour(self, CLIMB76_BOXES, debug_vis=True, secondary_boxes=CLIMB76_SECOND_BOXES)
        self.run_name = "g1ParkourLowClimb76Teacher"
