"""Nominal Rev10 physics and the flat Stage 1A observation/action interface."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from instinct_rl.amp_features import AMP_POLICY_DIM, AMP_POLICY_TERMS, G1_JOINT_ORDER
from . import ROOT


URDF = ROOT / "source/instinctlab/instinctlab/assets/resources/unitree_g1/official_rev10/g1_29dof_rev_1_0.urdf"
SUBSTEPS = 4
DT = .02
INITIAL_Z = .7585
N_DOF = len(G1_JOINT_ORDER)
SCAN_SIZE = AMP_POLICY_TERMS[0][1]

# Match unitree_g1.py's BeyondMimic drives, including Isaac's overrides of
# the URDF effort limits. Do not import the Isaac asset registry in MuJoCo.
# Values are (armature, torque limit in Nm, default angle in rad).
_DRIVES = {
    "hip_pitch": (.010177520, 88., -.312),
    "hip_roll": (.025101925, 139., 0.),
    "hip_yaw": (.010177520, 88., 0.),
    "knee": (.025101925, 139., .669),
    "ankle_pitch": (.007219450, 50., -.363),
    "ankle_roll": (.007219450, 50., 0.),
    "waist_roll": (.007219450, 50., 0.),
    "waist_pitch": (.007219450, 50., 0.),
    "waist_yaw": (.010177520, 88., 0.),
    "shoulder_pitch": (.003609725, 25., .2),
    "shoulder_roll": (.003609725, 25., .2),
    "shoulder_yaw": (.003609725, 25., 0.),
    "elbow": (.003609725, 25., .6),
    "wrist_roll": (.003609725, 25., 0.),
    "wrist_pitch": (.00425, 5., 0.),
    "wrist_yaw": (.00425, 5., 0.),
}


def _drive(name):
    key = name.removeprefix("left_").removeprefix("right_").removesuffix("_joint")
    inertia, limit, q = _DRIVES[key]
    return inertia, limit, -q if name == "right_shoulder_roll_joint" else q


ARMATURE, EFFORT, DEFAULT_Q = np.array([_drive(name) for name in G1_JOINT_ORDER]).T
_OMEGA = 10 * 2 * 3.1415926535
KP = ARMATURE * _OMEGA**2
KD = 4 * ARMATURE * _OMEGA


def load_rev10_spec(urdf: Path = URDF):
    """Import the tracked URDF and STL files in memory, keeping the source tree read-only."""
    doc = ET.parse(urdf).getroot()
    ET.SubElement(doc, "link", name="world")
    root = ET.SubElement(doc, "joint", name="floating_base_joint", type="floating")
    ET.SubElement(root, "parent", link="world")
    ET.SubElement(root, "child", link="pelvis")
    # MuJoCo's virtual filesystem works with both non-ASCII Windows paths and Linux.
    names = {elem.attrib["filename"] for elem in doc.iter("mesh")}
    assets = {name: (urdf.parent / name).read_bytes() for name in names}
    return mj.MjSpec.from_string(ET.tostring(doc, encoding="unicode"), assets=assets)


def build_spec(urdf: Path = URDF, friction=.6):
    """Shared plane, G1 and drives. A player can add fixed geometry before compilation."""
    if not np.isfinite(friction) or friction <= 0.:
        raise ValueError("Ground friction must be finite and positive.")
    spec = load_rev10_spec(urdf)
    spec.option.timestep = DT / SUBSTEPS
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.rgba[3] = 0.  # render the visual mesh only
            geom.friction[0] = friction
            if geom.type == mj.mjtGeom.mjGEOM_CYLINDER:
                geom.type = mj.mjtGeom.mjGEOM_CAPSULE

    spec.add_texture(name="tiles", type=mj.mjtTexture.mjTEXTURE_2D, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
                     width=256, height=256, rgb1=[.16, .20, .25], rgb2=[.22, .27, .32])
    mat = spec.add_material(name="grid", texuniform=True, texrepeat=[2, 2])
    mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    spec.worldbody.add_geom(name="ground", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, .1],
                            material="grid", friction=[friction, .005, .0001])
    spec.worldbody.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, -2, 4], dir=[.3, .5, -1],
                             diffuse=[.65, .65, .65], castshadow=True)
    for i, name in enumerate(G1_JOINT_ORDER):
        joint = spec.joint(name)
        joint.armature = ARMATURE[i]
        joint.damping = 0.  # the position actuator already provides Kd
        joint.actfrcrange[:] = [-EFFORT[i], EFFORT[i]]
        drive = spec.add_actuator(name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT,
                                  forcelimited=True, forcerange=[-EFFORT[i], EFFORT[i]])
        drive.set_to_position(kp=KP[i], kv=KD[i])
    return spec


def build_model(urdf: Path = URDF, friction=.6):
    return build_spec(urdf, friction).compile()


class G1:
    """One free pelvis, 29 independently driven joints, no mocap or support forces."""

    stop_on_fall = True

    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        base = model.joint("floating_base_joint").id
        if (model.nq, model.nv, model.nu) != (36, 35, 29) or model.jnt_type[base] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError("Expected a floating Rev10 pelvis and 29 driven joints.")
        self.pelvis = model.body("pelvis").id
        self.torso = model.body("torso_link").id
        self.ground = model.geom("ground").id
        self.root_q = model.jnt_qposadr[base]
        self.root_v = model.jnt_dofadr[base]
        joints = [model.joint(j).id for j in G1_JOINT_ORDER]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        self.drives = [model.actuator(j).id for j in G1_JOINT_ORDER]
        if not np.array_equal(model.actuator_trnid[self.drives, 0], joints):
            raise ValueError("G1 actuator targets do not match the policy joint order.")
        self.last_action = np.zeros(N_DOF, dtype=np.float32)
        self.reset()

    def reset(self, position=(0., 0., INITIAL_Z), *, yaw=0.):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[self.root_q:self.root_q+7] = (*position, np.cos(yaw/2), 0., 0., np.sin(yaw/2))
        self.data.qpos[self.q] = DEFAULT_Q
        self.data.ctrl[self.drives] = DEFAULT_Q
        self.last_action.fill(0.)
        mj.mj_forward(self.model, self.data)

    @property
    def rotation(self):
        return self.data.xmat[self.pelvis].reshape(3, 3)

    @property
    def position(self):
        return self.data.xpos[self.pelvis]

    @property
    def fallen(self):
        # Playback stop heuristic, independent of Isaac's contact termination.
        return self.position[2] < .35 or self.rotation[2, 2] < .35

    @property
    def stopped(self):
        return self.stop_on_fall and self.fallen

    def yaw_rotation(self):
        axis = self.rotation[:2, 0]
        c, s = axis / max(np.linalg.norm(axis), 1.e-9)
        return np.array([[c, -s], [s, c]])

    def velocity(self):
        """Heading-frame planar and world yaw velocities for display only."""
        v = self.data.qvel[self.root_v:self.root_v+6]
        return np.r_[self.yaw_rotation().T @ v[:2], self.rotation[2] @ v[3:6]]

    def proprioception(self):
        """Current pelvis and joint channels in policy order, before history stacking."""
        d = self.data
        # MuJoCo stores angular free-joint velocity in the body frame already.
        omega = d.qvel[self.root_v+3:self.root_v+6]
        return -self.rotation[2], omega, d.qpos[self.q] - DEFAULT_Q, d.qvel[self.v], self.last_action

    def observe(self, command):
        d = self.data
        # All 16 x 17 vertical rays hit the *same* infinite plane. Isaac Lab
        # subtracts 0.5 m from the link origin height, not the ray start (+20 m).
        height = d.xpos[self.torso, 2] - d.geom_xpos[self.ground, 2] - .5
        scan = np.full(SCAN_SIZE, np.clip(height, -1., 1.))
        obs = np.concatenate((scan, command, *self.proprioception())).astype(np.float32)
        if obs.shape != (AMP_POLICY_DIM,) or not np.isfinite(obs).all():
            raise ValueError("Invalid G1 policy observation.")
        return obs

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (N_DOF,) or not np.isfinite(action).all():
            raise ValueError("Expected 29 finite action offsets.")
        # No tanh, position clipping or extra scale. MuJoCo's position servos
        # recompute and limit the torque at each of the four physics substeps.
        self.last_action[:] = action
        self.data.ctrl[self.drives] = DEFAULT_Q + action
        self._advance_physics()
        mj.mj_forward(self.model, self.data)  # refresh body transforms at the new time
        if self.data.warning.number.any() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError(f"MuJoCo warning at t={self.data.time:.3f}s: {self.data.warning.number}")

    def _advance_physics(self):
        # The camera player needs the intermediate 5 ms poses.
        mj.mj_step(self.model, self.data, nstep=SUBSTEPS)
