"""Interactive MuJoCo playback. GLFW exposes both key presses and releases."""

import time

import glfw
import mujoco as mj
import numpy as np

from .limits_panel import HEIGHT, WIDTH, LimitsPanel
from .robot import DT


_KEYS = {getattr(glfw, "KEY_" + key): key for key in (*"WSADQERPGT123", "SPACE")}


def _bind_controls(window, keyboard, camera, panel):
    def on_key(win, key, scancode, action, mods):
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_L and action == glfw.PRESS:
            panel.toggle()
        elif key in _KEYS:
            if action == glfw.PRESS:
                keyboard.press(_KEYS[key])
            elif action == glfw.RELEASE:
                keyboard.release(_KEYS[key])

    def on_focus(win, focused):
        if not focused:
            # GLFW releases held keys when focus changes. Don't leave a stale
            # command or a mouse drag active in the other window.
            keyboard.press("SPACE")
            panel.drag = None

    def on_scroll(win, dx, dy):
        camera.distance = np.clip(camera.distance * np.exp(-.1 * dy), .6, 12.)

    previous = glfw.get_cursor_pos(window)

    def on_move(win, x, y):
        nonlocal previous
        if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            camera.azimuth -= .3 * (x - previous[0])
            camera.elevation = np.clip(camera.elevation - .3 * (y - previous[1]), -89., -2.)
        previous = (x, y)

    for target in (window, panel.window):
        glfw.set_key_callback(target, on_key)
        glfw.set_window_focus_callback(target, on_focus)
    glfw.set_scroll_callback(window, on_scroll)
    glfw.set_cursor_pos_callback(window, on_move)


def _poll_controls(window, keyboard, panel):
    glfw.poll_events()
    if glfw.window_should_close(panel.window):
        glfw.set_window_should_close(panel.window, False)
        panel.toggle()
    # Check the pair after all queued focus events so switching windows
    # does not pause the simulation. Alt-Tab still stops and pauses it.
    if not any(glfw.get_window_attrib(win, glfw.FOCUSED) for win in (window, panel.window)):
        keyboard.press("SPACE")
        keyboard.paused = True


def _window_layout():
    # Wayland compositors position their own windows.
    if hasattr(glfw, "get_platform") and glfw.get_platform() == glfw.PLATFORM_WAYLAND:
        return 1280, 800, None
    monitor = glfw.get_primary_monitor()
    if not monitor or not hasattr(glfw, "get_monitor_workarea"):
        return 1280, 800, None
    x, y, w, h = glfw.get_monitor_workarea(monitor)
    width = min(1280, max(640, w - WIDTH - 64))
    height = min(800, max(440, h - 78))
    left = x + max(0, (w - width - WIDTH - 32) // 2)
    top = y + max(40, (h - max(height, HEIGHT)) // 2)
    return width, height, (left, top, min(left + width + 32, x + w - WIDTH - 10))


def _velocity_arrows(scene, robot, command, measured):
    # Green is the command, blue the measured planar velocity. One m/s = 0.5 m.
    for velocity, dz, color in ((command, .78, [0., 1., .25, 1.]), (measured, .66, [.12, .5, 1., 1.])):
        if np.linalg.norm(velocity[:2]) < .01 or scene.ngeom >= scene.maxgeom:
            continue
        start = robot.position + [0., 0., dz]
        end = start + np.r_[.5 * (robot.yaw_rotation() @ velocity[:2]), 0.]
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                        np.eye(3).ravel(), np.array(color, dtype=np.float32))
        mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_ARROW, .017, start, end)
        scene.ngeom += 1


def _draw_depth(robot, width, height, context):
    """Read-only preview of the four delayed policy frames, oldest first."""
    frames, ages = robot.depth_preview()
    h, w = frames.shape[1:3]
    scale = min(4, width // (w * 3), (height // len(ages) - 34) // h)
    if scale < 1:
        return
    left = width - w * scale - 8
    for i, (image, tap, age) in enumerate(zip(frames, robot.depth_taps, ages)):
        bottom = height - (i + 1) * (h * scale + 34)
        rect = mj.MjrRect(left, bottom, w * scale, h * scale)
        pixels = image[::-1].repeat(scale, axis=0).repeat(scale, axis=1)
        mj.mjr_drawPixels(pixels.ravel(), None, rect, context)
        label = mj.MjrRect(left - 150, bottom + h * scale, w * scale + 150, 34)
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPRIGHT, label,
                       f"t-{tap}   {age:.0f} ms", "", context)


def _draw(window, robot, camera, scene, option, context, keyboard, command):
    width, height = glfw.get_framebuffer_size(window)
    if width == 0 or height == 0:
        return
    rect = mj.MjrRect(0, 0, width, height)
    camera.lookat[:2] = robot.position[:2]
    if keyboard.spawn is None:
        camera.lookat[2] = .8
    else:
        # Follow the change in elevation without reproducing every stride in the camera.
        camera.lookat[2] += .1 * (robot.position[2] - camera.lookat[2])
    mj.mjv_updateScene(robot.model, robot.data, option, None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
    measured = robot.velocity()
    _velocity_arrows(scene, robot, command, measured)
    mj.mjr_render(rect, scene, context)
    status = "FALLEN - R to reset" if robot.stopped else ("PAUSED - P to resume" if keyboard.paused else "RUNNING")
    if keyboard.spawn is not None:
        # A visual reference for manual quarter turns. Never feed it into the student.
        heading = np.degrees(np.arctan2(robot.rotation[1, 0], robot.rotation[0, 0]))
        status += f"    Heading {heading:+.1f} deg    {robot.scene_label}"
    x, y, yaw = keyboard.limits
    info = (f"G1    {status}    {robot.data.time:.1f} s\n"
            f"Limits    X {x:.2f}    Y {y:.2f}    Z yaw {yaw:.2f}\n"
            "Heading frame    vx    vy    yaw rate  (m/s, m/s, rad/s)\n"
            f"Target  (green)    {command[0]:+.2f}    {command[1]:+.2f}    {command[2]:+.2f}\n"
            f"Actual  (blue)      {measured[0]:+.2f}    {measured[1]:+.2f}    {measured[2]:+.2f}")
    help_text = ("W/S forward/back    A/D strafe    Q/E turn    1/2/3 presets\n"
                 "L limits    Space stop    P pause    R reset    Esc quit")
    if keyboard.spawn in ("ground", "platform"):
        help_text += f"\nG ground    T platform    Reset location: {keyboard.spawn}"
    mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, rect, info, "", context)
    mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT, rect, help_text, "", context)
    if getattr(robot, "show_depth_camera", False):
        _draw_depth(robot, width, height, context)
    glfw.swap_buffers(window)


def run_viewer(robot, policy, keyboard, *, title="Stage 1A"):
    error = "Cannot open a GLFW window. Use a graphical desktop with OpenGL (DISPLAY on Linux) or --headless."
    if not glfw.init():
        raise RuntimeError(error)
    window = context = panel = None
    try:
        width, height, position = _window_layout()
        window = glfw.create_window(width, height, f"G1 | {title} | MuJoCo", None, None)
        if not window:
            raise RuntimeError(error)
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        camera = mj.MjvCamera()
        mj.mjv_defaultCamera(camera)
        camera.distance, camera.azimuth, camera.elevation = 3., 55., -13.
        if keyboard.spawn is not None:
            camera.distance, camera.azimuth, camera.elevation = 4.8, 60., -18.
            camera.lookat[2] = robot.position[2]
        panel = LimitsPanel(window, keyboard)
        if position is not None:
            left, top, panel_left = position
            glfw.set_window_pos(window, left, top)
            glfw.set_window_pos(panel.window, panel_left, top)
        _bind_controls(window, keyboard, camera, panel)
        scene = mj.MjvScene(robot.model, maxgeom=500)
        option = mj.MjvOption()
        scale = mj.mjtFontScale.mjFONTSCALE_150 if width >= 1000 else mj.mjtFontScale.mjFONTSCALE_100
        context = mj.MjrContext(robot.model, scale)
        deadline = time.perf_counter()
        while not glfw.window_should_close(window):
            _poll_controls(window, keyboard, panel)
            if glfw.window_should_close(window):
                break
            if keyboard.reset:
                if keyboard.spawn is None:
                    robot.reset()
                else:
                    robot.reset(keyboard.spawn)
                    camera.lookat[2] = robot.position[2]
                keyboard.reset = False
            command = keyboard.command()
            if not keyboard.paused and not robot.stopped:
                robot.step(policy(robot.observe(command)))
            _draw(window, robot, camera, scene, option, context, keyboard, command)
            panel.draw()
            # Keep the policy timestep fixed even when remote rendering is slow.
            deadline = max(deadline + DT, time.perf_counter())
            time.sleep(max(0., deadline - time.perf_counter()))
    finally:
        if panel is not None:
            panel.close()
        if context is not None:
            context.free()
        if window:
            glfw.destroy_window(window)
        glfw.terminate()
