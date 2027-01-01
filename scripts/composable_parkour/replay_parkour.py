"""Browse PHP BIN clips, motion/terrain pairs and G1 NPZ frames without stepping physics."""

import argparse
from pathlib import Path
import sys
import time

import glfw
import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.composable_parkour import parkour_bin, parkour_library as library
from scripts.composable_parkour.replay_climb58 import source_poses
from scripts.sim2sim.robot import load_rev10_spec
from instinct_rl.composable_parkour.reference import NPZ


PARKOUR = NPZ.parents[1]
MOTIONS = ("LowStep", "Climb58", "LowClimb76")
SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0)
SIDES = ("left", "right")


def motion_path(name, clip=2):
    if name == "Climb58":
        return NPZ.with_name(f"climb_58_clip_{clip:02d}_retargeted.npz")
    folder = PARKOUR / {"LowStep": "low_step", "LowClimb76": "low_climb_76"}[name]
    return next(folder.glob("*_retargeted.npz"))


def motion_label(path):
    if path.parent.name == "climb_58":
        return path.stem.replace("climb_58_", "Climb58 / ").removesuffix("_retargeted")
    return {"low_step": "LowStep", "low_climb_76": "LowClimb76"}.get(path.parent.name, path.stem)


def obstacles(npz):
    # In multi-box files the singular fields duplicate the first box.
    if "obstacle_positions" in npz:
        keys = ("obstacle_positions", "obstacle_quats", "obstacle_sizes")
    elif "obstacle_pos" in npz:
        keys = ("obstacle_pos", "obstacle_quat", "obstacle_size")
    else:
        return []
    return list(zip(*(np.atleast_2d(npz[k]) for k in keys), strict=True))


def build_model(boxes):
    spec = load_rev10_spec()
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.rgba[3] = 0
    world = spec.worldbody
    spec.visual.headlight.ambient[:] = .3
    spec.visual.headlight.specular[:] = .2
    spec.visual.rgba.haze[:] = [.14, .19, .24, 1.]
    spec.add_texture(name="sky", type=mj.mjtTexture.mjTEXTURE_SKYBOX, builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
                     width=256, height=1536, rgb1=[.045, .075, .12], rgb2=[.24, .30, .36])
    spec.add_texture(name="tiles", type=mj.mjtTexture.mjTEXTURE_2D, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
                     width=256, height=256, rgb1=[.17, .21, .26], rgb2=[.21, .26, .31])
    mat = spec.add_material(name="floor", texuniform=True, texrepeat=[2, 2])
    mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    world.add_geom(name="ground", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, .1], material="floor")
    for i, (pos, quat, size) in enumerate(boxes):
        # Keep the recorded centre, even when the bottom is below ground (Climb58).
        world.add_geom(name=f"box_{i}", type=mj.mjtGeom.mjGEOM_BOX, size=size / 2,
                       pos=pos, quat=quat, rgba=[.16, .53, .6, 1.])
    world.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, -2, 4], dir=[.3, .5, -1],
                    diffuse=[.5, .5, .5], castshadow=True)
    return spec.compile()


class Clip:
    """Raw source poses and matching Rev10 geometry in the recorded world frame."""

    def __init__(self, path, start=0, end=None, variant=0):
        self.path = path
        self.variant = variant
        self.name = motion_label(path)
        with np.load(path, allow_pickle=False) as npz:
            self.joint_names = npz["joint_names"].tolist()
            if path.name.endswith("_motion.npz"):
                self.name = path.parent.name.removeprefix("php-").removesuffix("-v1")
                self.fps, self.root_pos, self.root_quat, self.joint_pos, boxes = library.read_php(path, npz, variant)
            else:
                self.fps = float(npz["framerate"])
                self.root_pos = npz["base_pos_w"]
                self.root_quat = npz["base_quat_w"]  # WXYZ, as in MuJoCo
                self.joint_pos = npz["joint_pos"]
                boxes = obstacles(npz)
        self._build_scene(boxes, start, end)

    def _build_scene(self, boxes, start=0, end=None):
        self.num_frames = len(self.root_pos)
        self.start = start
        self.end = self.num_frames - 1 if end is None else end
        if not 0 <= self.start <= self.end < self.num_frames:
            raise ValueError(f"{self.name} requires 0 <= start-frame <= end-frame < {self.num_frames}")
        if not np.isfinite(self.fps) or self.fps <= 0 or len(set(self.joint_names)) != 29:
            raise ValueError("Expected a positive frame rate and 29 distinct G1 joints")
        self.model = build_model(boxes)
        self.poses = source_poses(self.model, self)
        self.data = mj.MjData(self.model)
        self.show(self.start)
        self.knees = [self.model.body(f"{side}_knee_link").id for side in SIDES]
        self.ends = [self._mesh(f"{side}_{part}") for part in ("ankle_roll_link", "rubber_hand") for side in SIDES]
        self.boxes = [self.model.geom(f"box_{i}").id for i in range(len(boxes))]
        self.tops = [self.data.geom_xpos[i, 2] + abs(self.data.geom_xmat[i, 6:]) @ self.model.geom_size[i]
                     for i in self.boxes]
        self.dimensions = "\n".join(f"#{j}    {x:.3f} x {y:.3f} x {z:.3f}"
                                    for j, (_, _, (x, y, z)) in enumerate(boxes, 1))

    def _mesh(self, name):
        # Fixed rubber hands are fused into the wrists by the URDF importer.
        m = self.model
        mesh = m.mesh(name).id
        geom = np.flatnonzero((m.geom_type == mj.mjtGeom.mjGEOM_MESH) & (m.geom_dataid == mesh))[0]
        first = m.mesh_vertadr[mesh]
        return geom, m.mesh_vert[first:first + m.mesh_vertnum[mesh]]

    def show(self, frame):
        self.data.qpos[:] = self.poses[frame]
        self.data.time = frame / self.fps
        mj.mj_forward(self.model, self.data)

    def heights(self):
        # Lowest world Z of each visual mesh, so a tilted foot or hand is measured at its surface.
        d = self.data
        return [d.geom_xpos[i, 2] + (vertices @ d.geom_xmat[i, 6:]).min() for i, vertices in self.ends]

    def side_view(self, camera, aspect):
        path = self.root_pos[self.start:self.end + 1]
        delta = self.root_pos[-1, :2] - self.root_pos[0, :2]
        yaw = np.arctan2(delta[1], delta[0])
        camera.azimuth = np.degrees(yaw) + 90
        camera.elevation = -12
        camera.lookat[:] = (path.min(0) + path.max(0)) / 2
        camera.lookat[2] -= .08
        span = np.ptp(path[:, :2] @ np.array([np.cos(yaw), np.sin(yaw)]))
        camera.distance = max(3.6, (span + 1.5) / (2 * aspect * np.tan(np.radians(self.model.vis.global_.fovy / 2))))


class BinClip(Clip):
    def __init__(self, database, number):
        self.database, self.number = database, number
        self.name, self.path = database.name, database.path
        self.fps = parkour_bin.FPS
        self.offset = int(database.starts[number])
        frames = slice(self.offset, int(database.stops[number]))
        self.joint_names = parkour_bin.JOINT_NAMES.tolist()
        self.joint_pos = database.joints[frames]
        self.root_pos, self.root_quat = database.pos[frames], database.quat[frames]
        # Differentiate within one clip only, in source seconds, independent of playback speed.
        self.speed_xy = np.linalg.norm(np.gradient(self.root_pos[:, :2], axis=0), axis=1) * self.fps
        box = database.boxes[number]
        self._build_scene([tuple(np.asarray(box[k]) for k in ("pos", "quat", "size"))])

    def side_view(self, camera, aspect):
        super().side_view(camera, aspect)
        # The full Step clip turns back on itself. Frame its whole path, not just the endpoints.
        path = self.root_pos[self.start:self.end + 1, :2]
        delta = path[-1] - path[0]
        if np.linalg.norm(delta) > .05:
            camera.azimuth = np.degrees(np.arctan2(delta[1], delta[0])) + 90
        forward = np.array([np.cos(np.radians(camera.azimuth)), np.sin(np.radians(camera.azimuth))])
        relative = path - camera.lookat[:2]
        width = np.abs(relative @ np.array([forward[1], -forward[0]])) + .65
        half_fov = np.tan(np.radians(self.model.vis.global_.fovy / 2))
        camera.distance = max(3.6, (np.maximum(width / aspect, 1.25) / half_fov - relative @ forward).max())


class Playback:
    def __init__(self, clip, speed, keypoints, paths=None, follow=False):
        self.speed = speed
        self.keypoints = keypoints
        self.paths = paths
        self.index = 0
        self.follow = follow
        self.loop = True
        self.repeat_one = False
        self.saved = [] if isinstance(clip, BinClip) else library.selections()
        self.message = ""
        self.reset(clip)

    def reset(self, clip):
        self.clip = clip
        self.cursor = float(clip.start)
        self.paused = False
        self.message = ""

    def switch(self, offset):
        self.index = (self.index + offset) % len(self.paths)
        self.reset(Clip(self.paths[self.index], variant=self.clip.variant))

    def save(self):
        try:
            self.saved = library.save_selection(self.clip.path)
            self.message = f"Saved  |  {len(self.saved)} selected"
        except (OSError, ValueError) as exc:
            self.message = "Save failed - check console"
            print(exc, file=sys.stderr)

    @property
    def frame(self):
        return int(self.cursor)

    def advance(self, elapsed):
        if self.paused:
            return
        c = self.clip
        self.cursor += elapsed * c.fps * self.speed
        if self.cursor >= c.end + 1:
            if self.paths and len(self.paths) > 1 and not self.repeat_one and (
                self.index + 1 < len(self.paths) or self.loop
            ):
                self.switch(1)
            elif self.loop:
                self.cursor = c.start + (self.cursor - c.start) % (c.end + 1 - c.start)
            else:
                self.cursor, self.paused = c.end, True

    def key(self, key):
        c = self.clip
        if key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif self.paths and key in (glfw.KEY_PAGE_UP, glfw.KEY_PAGE_DOWN):
            self.switch(1 if key == glfw.KEY_PAGE_DOWN else -1)
        elif self.paths and not self.paused and key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            self.switch(1 if key == glfw.KEY_RIGHT else -1)
        elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT, glfw.KEY_COMMA, glfw.KEY_PERIOD):
            self.paused = True
            offset = 1 if key in (glfw.KEY_RIGHT, glfw.KEY_PERIOD) else -1
            self.cursor = min(c.end, max(c.start, self.frame + offset))
        elif key == glfw.KEY_R:
            self.reset(c)
        elif key == glfw.KEY_L:
            # Cycle playlist -> single motion -> no repeat. Single-file playback remains a toggle.
            if self.paths and self.loop and not self.repeat_one:
                self.repeat_one = True
            else:
                self.repeat_one = False
                self.loop = not self.loop
        elif key == glfw.KEY_S:
            self.save()
        elif key == glfw.KEY_K:
            self.keypoints = not self.keypoints
        elif key in (glfw.KEY_UP, glfw.KEY_DOWN):
            index = SPEEDS.index(self.speed) + (1 if key == glfw.KEY_UP else -1)
            self.speed = SPEEDS[min(len(SPEEDS) - 1, max(0, index))]


class BinPlayback(Playback):
    def __init__(self, database, args):
        self.padding = (args.pre_frames, args.post_frames)
        self.marks = (args.start_frame, args.end_frame)
        self.mode = args.mode
        clip = BinClip(database, int(args.mirror))
        super().__init__(clip, args.speed, args.keypoints, follow=args.follow)
        self.set_mode(self.mode)

    def set_mode(self, mode):
        c = self.clip
        c.start, c.end = c.database.bounds(c.number, mode, *self.padding, self.marks)
        self.mode = mode
        self.reset(c)

    def switch(self, offset):
        names = parkour_bin.DATABASES
        index = (names.index(self.clip.name) + offset) % len(names)
        db = parkour_bin.Database(names[index])
        self.reset(BinClip(db, self.clip.number))
        self.marks = (None, None)
        self.set_mode(self.mode if self.mode in db.windows else "full")

    def key(self, key):
        c = self.clip
        try:
            if key in (glfw.KEY_UP, glfw.KEY_DOWN):
                self.switch(1 if key == glfw.KEY_DOWN else -1)
            elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
                super().key(glfw.KEY_UP)
            elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
                super().key(glfw.KEY_DOWN)
            elif glfw.KEY_1 <= key <= glfw.KEY_4:
                self.set_mode(parkour_bin.MODES[key - glfw.KEY_1])
            elif key == glfw.KEY_M:
                # Change the recorded pose AND terrain, keeping the local cursor and I/O marks.
                other = BinClip(c.database, c.number ^ 1)
                other.start, other.end = c.start, c.end
                self.clip = other
                self.message = ""
            elif key in (glfw.KEY_I, glfw.KEY_O):
                self.marks = (self.frame, self.marks[1]) if key == glfw.KEY_I else (self.marks[0], self.frame)
                self.message = ""
            elif key == glfw.KEY_S:
                target = c.database.export(c.number, self.marks)
                self.message = f"Saved: {target.name}"
            else:
                super().key(key)
        except (OSError, ValueError) as exc:
            self.message = str(exc)

    def hud(self):
        c = self.clip
        db = c.database
        global_frame = c.offset + self.frame
        state = "Paused" if self.paused else "Playing"
        info = (f"{db.path.name}    {parkour_bin.DATABASES.index(c.name) + 1} / {len(parkour_bin.DATABASES)}\n"
                f"Clip {c.number:02d}  {'Mirror' if c.number else 'Original'}    {self.mode.upper()}  {c.start} - {c.end}\n"
                f"BIN {global_frame} / {len(db.pos)}    Local {self.frame} / {c.num_frames}\n"
                f"{state}   {self.speed:g}x   {c.data.time:.3f} s   60 Hz   {'Loop' if self.loop else 'Once'}"
                f"   {'Follow' if self.follow else 'Free'}")
        for mode, (a, b, end) in db.windows_for(c.number).items():
            status = "  ENTRY" if a <= global_frame < b else ""
            info += f"\n{mode.upper()}   BIN [{a}, {b})    end {end}{status}"
        first, last = ("--" if mark is None else mark for mark in self.marks)
        info += f"\nCut (local)    I  {first}    O  {last}"
        if self.message:
            info += f"\n{self.message}"
        help_text = ("Up / Down database    Left / Right step    Space pause    R restart    +/- speed    L loop\n"
                     "1 Full    2 Up    3 Down    4 Custom    M mirror    F follow    V side    K points\n"
                     "I start    O end    S export    Esc quit")
        return info, help_text


def draw_points(scene, clip):
    d = clip.data
    for j, color in enumerate(([.1, .92, 1., 1.], [1., .45, .08, 1.])):
        for pos, radius in ((d.geom_xpos[clip.ends[j][0]], .05), (d.xpos[clip.knees[j]], .066),
                            (d.geom_xpos[clip.ends[2 + j][0]], .05)):
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, radius), pos,
                            np.eye(3).ravel(), np.array(color, dtype=np.float32))
            scene.ngeom += 1
    # Trace each original top face, including the overlap in LowClimb76.
    for i in clip.boxes:
        corners = np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) * clip.model.geom_size[i]
        points = d.geom_xpos[i] + corners @ d.geom_xmat[i].reshape(3, 3).T
        for j, point in enumerate(points):
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), np.array([.65, .97, 1., 1.], dtype=np.float32))
            mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, .004, points[j - 1], point)
            scene.ngeom += 1


def npz_hud(player):
    c = player.clip
    status = "Paused" if player.paused else "Playing"
    loop = "Loop all" if player.paths and not player.repeat_one else "Loop one"
    saved = player.message or ("Selected" if c.path.as_posix() in player.saved else "")
    count = len(player.paths) if player.paths else 1
    info = (f"{c.name}    {player.index + 1} / {count}    {saved}\n{c.path.name}\n"
            f"{status}    {player.speed:g}x    {loop if player.loop else 'Once'}    "
            f"{'Follow' if player.follow else 'Free'}\n"
            f"Frame {player.frame} / {c.num_frames}    {c.data.time:.3f} s    {c.fps:g} Hz")
    if c.start or c.end != c.num_frames - 1:
        info += f"    Range {c.start} - {c.end}"
    if player.paths:
        browse = "Left / Right: frame" if player.paused else "Left / Right: motion"
        switch = f"{browse}    PgUp / PgDn: motion    , / .: frame"
    else:
        switch = "Left / Right: frame    1 / 2 / 3: motion    [ / ]: Climb58 clip"
    help_text = (f"{switch}    Up / Down: speed\n"
                 "Space pause    R restart    L loop    S save    F follow    V side    K points    Esc quit")
    return info, help_text


def draw_hud(rect, context, player):
    c = player.clip
    info, help_text = player.hud() if hasattr(player, "hud") else npz_hud(player)
    feet_l, feet_r, hand_l, hand_r = c.heights()
    tops = " / ".join(dict.fromkeys(f"{z:.3f}" for z in c.tops))
    heights = (f"World Z (m)    Pelvis  {c.data.body('pelvis').xpos[2]:.3f}\n"
               f"Feet     L {feet_l:.3f}    R {feet_r:.3f}\n"
               f"Hands  L {hand_l:.3f}    R {hand_r:.3f}")
    if isinstance(c, BinClip):
        heights += f"\nPelvis XY speed  {c.speed_xy[player.frame]:.3f} m/s"
    if c.boxes:
        heights += f"\nBox top  {tops} m\n{len(c.boxes)} box(es)    X x Y x Z (m)\n{c.dimensions}"
    if player.keypoints:
        info += "\nLeft cyan / Right orange"
    grid = mj.mjtGridPos
    for corner, text in ((grid.mjGRID_TOPLEFT, info), (grid.mjGRID_TOPRIGHT, heights),
                         (grid.mjGRID_BOTTOMLEFT, help_text)):
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, corner, rect, text, "", context)
    progress = (player.frame - c.start + 1) / (c.end - c.start + 1)
    mj.mjr_rectangle(mj.MjrRect(0, 0, round(rect.width * progress), 4), .1, .85, .89, 1.)


def run(window, args, path, player):
    camera, option = mj.MjvCamera(), mj.MjvOption()
    mj.mjv_defaultCamera(camera)
    pending = []
    previous = glfw.get_cursor_pos(window)
    clip_id = getattr(args, "clip", None)
    bin_mode = isinstance(player, BinPlayback)
    context = None

    def on_key(win, key, scancode, action, mods):
        step = key in (glfw.KEY_COMMA, glfw.KEY_PERIOD) or (
            (player.paused or not player.paths) and key in (glfw.KEY_LEFT, glfw.KEY_RIGHT)
        )
        if action == glfw.PRESS or (action == glfw.REPEAT and step):
            pending.append(key)

    def on_move(win, x, y):
        nonlocal previous
        dx, dy = x - previous[0], y - previous[1]
        previous = (x, y)
        if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT):
            action = mj.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_RIGHT):
            action = mj.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        h = max(1, glfw.get_window_size(win)[1])
        mj.mjv_moveCamera(player.clip.model, action, dx / h, dy / h, scene, camera)

    def on_scroll(win, dx, dy):
        camera.distance = np.clip(camera.distance * np.exp(-.12 * dy), .3, 40.)

    def side_view():
        w, h = glfw.get_window_size(window)
        player.clip.side_view(camera, w / h if w and h else 1.6)
        if player.follow:
            camera.distance = 3.7
            camera.lookat[:2] = player.clip.root_pos[player.frame, :2]

    glfw.set_key_callback(window, on_key)
    glfw.set_cursor_pos_callback(window, on_move)
    glfw.set_scroll_callback(window, on_scroll)
    try:
        while not glfw.window_should_close(window):
            c = player.clip
            if context is None:
                glfw.set_window_title(window, f"G1 Parkour  |  {c.name}  |  {c.path.name}")
                scene = mj.MjvScene(c.model, maxgeom=c.model.ngeom + 4 * len(c.boxes) + 100)
                scale = 150 if glfw.get_framebuffer_size(window)[0] >= 1100 else 100
                context = mj.MjrContext(c.model, scale)
                side_view()
                previous_frame = player.frame
                last = None
            now = time.perf_counter()
            target = c.path
            for key in pending:
                if key == glfw.KEY_ESCAPE:
                    return
                if clip_id is not None and not bin_mode and not player.paths and glfw.KEY_1 <= key <= glfw.KEY_3:
                    target = motion_path(MOTIONS[key - glfw.KEY_1], clip_id)
                elif clip_id is not None and not bin_mode and not player.paths and key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
                    clip_id = (clip_id + (1 if key == glfw.KEY_RIGHT_BRACKET else -1)) % 6
                    target = motion_path("Climb58", clip_id)
                elif key in (glfw.KEY_V, glfw.KEY_F):
                    player.follow = key == glfw.KEY_F and not player.follow
                    side_view()
                    previous_frame = player.frame
                else:
                    player.key(key)
                    if bin_mode and glfw.KEY_1 <= key <= glfw.KEY_4:
                        side_view()
                        previous_frame = player.frame
            if last is not None and not pending:
                player.advance(now - last)
            pending.clear()
            if target != c.path:
                # Frame bounds belong to the requested file only.
                player.reset(Clip(target, args.start_frame, args.end_frame, args.terrain_variant)
                             if target == path else Clip(target))
            if player.clip is not c:
                context.free()
                context = None
                continue
            width, height = glfw.get_framebuffer_size(window)
            if width and height:
                if player.follow:
                    # Preserve any mouse pan while following the horizontal pelvis displacement.
                    camera.lookat[:2] += c.root_pos[player.frame, :2] - c.root_pos[previous_frame, :2]
                    previous_frame = player.frame
                c.show(player.frame)
                rect = mj.MjrRect(0, 0, width, height)
                mj.mjv_updateScene(c.model, c.data, option, None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
                if player.keypoints:
                    draw_points(scene, c)
                mj.mjr_render(rect, scene, context)
                draw_hud(rect, context, player)
                glfw.swap_buffers(window)
            # Exclude first-frame shader compilation from the source playback clock.
            last = now if last is not None else time.perf_counter()
            wait = 1 / 30 if player.paused or not width else 1 / 120
            glfw.wait_events_timeout(max(.0001, wait - (time.perf_counter() - now)))
    finally:
        if context is not None:
            context.free()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    names = {name.lower(): name for name in MOTIONS}
    source.add_argument("--motion", choices=MOTIONS,
                        type=lambda s: names.get(s.lower().replace("_", ""), s))
    source.add_argument("--npz", type=Path, help="Single *_motion.npz with its terrain, or *_retargeted.npz")
    source.add_argument("--dataset", choices=(*library.DATASETS, "all"), help="Browse an official PHP release")
    source.add_argument("--recommended", action="store_true", help="Play the eight suggested PHP clips in order")
    source.add_argument("--database", "--bin", nargs="?", const="all", choices=("all", *parkour_bin.DATABASES),
                        type=lambda s: s.lower().removeprefix("database_g1_").removesuffix(".bin"),
                        help="Browse original 60 Hz PHP databases, starting at the specified database")
    parser.add_argument("--mode", choices=parkour_bin.MODES, type=str.lower, help="BIN preview mode")
    parser.add_argument("--mirror", action="store_true", help="Use the paired recorded BIN clip and terrain")
    parser.add_argument("--pre-frames", type=int, default=30, help="BIN preview frames before entry")
    parser.add_argument("--post-frames", type=int, default=30, help="BIN preview frames after the end boundary")
    parser.add_argument("--export", action="store_true", help="Export an explicit BIN cut without opening a window")
    parser.add_argument("--keyword", help="Case-insensitive filename filter (defaults to all four PHP datasets)")
    parser.add_argument("--terrain-variant", type=int, default=0, help="PHP terrain column (default 0)")
    parser.add_argument("--follow", action="store_true", help="Start with the camera following the pelvis (F)")
    parser.add_argument("--clip", type=lambda s: int(s.removeprefix("clip_")), choices=range(6), default=2,
                        help="Climb58 clip number (00-05, default 02)")
    parser.add_argument("--start-frame", type=int, help="First frame, zero-based and clip-local for BIN")
    parser.add_argument("--end-frame", type=int, help="Last source frame, inclusive")
    parser.add_argument("--speed", type=float, choices=SPEEDS, default=1.)
    parser.add_argument("--keypoints", action="store_true", help="Show foot, knee and hand markers (K)")
    args = parser.parse_args()
    if args.keyword and (args.motion or args.npz or args.database):
        parser.error("Use --keyword with a dataset or playlist")
    if not args.database and (args.mode or args.mirror or args.export):
        parser.error("--mode, --mirror and --export require --database")
    paths = None
    try:
        if args.database:
            db = parkour_bin.Database(parkour_bin.DATABASES[0] if args.database == "all" else args.database)
            path = db.path
            marks = args.start_frame, args.end_frame
            args.mode = args.mode or ("full" if marks == (None, None) else "custom")
            if args.export or marks != (None, None):
                db.bounds(int(args.mirror), "custom", marks=marks)
            if args.export:
                db.export(int(args.mirror), marks)
                return
            player = BinPlayback(db, args)
            print(f"Mark local frames with I / O. Press S to export to {parkour_bin.OUTPUT}")
        else:
            args.start_frame = args.start_frame or 0
            if args.dataset or args.recommended or args.keyword:
                if args.start_frame or args.end_frame is not None:
                    parser.error("Use --npz or --motion for a frame range within one motion")
                paths = library.playlist(args.dataset or "all", args.keyword or "", args.recommended)
                path = paths[0]
                print(f"{len(paths)} motions. Press S to save to {library.SELECTION}")
            elif args.npz:
                path = args.npz.expanduser().resolve()
                if path.parent == NPZ.parent:
                    args.clip = next((i for i in range(6) if path == motion_path("Climb58", i)), args.clip)
            else:
                path = motion_path(args.motion or "LowStep", args.clip)
            clip = Clip(path, args.start_frame, args.end_frame, args.terrain_variant)
            player = Playback(clip, args.speed, args.keypoints, paths, args.follow)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    launch(parser, args, path, player)


def launch(parser, args, path, player):
    if not glfw.init():
        parser.error("GLFW needs a desktop with OpenGL")
    window = None
    try:
        mode = glfw.get_video_mode(glfw.get_primary_monitor())
        w, h = mode.size
        window = glfw.create_window(min(1280, w - 80), min(800, h - 120), "G1 Parkour", None, None)
        if not window:
            parser.error("Could not open a GLFW window")
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        run(window, args, path, player)
    finally:
        if window:
            glfw.destroy_window(window)
        glfw.terminate()


if __name__ == "__main__":
    main()
