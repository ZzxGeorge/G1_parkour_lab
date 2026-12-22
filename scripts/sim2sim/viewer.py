"""Interactive MuJoCo playback. GLFW exposes both key presses and releases."""

import time

import glfw
import mujoco as mj
import numpy as np

from .robot import DT


_KEYS = {getattr(glfw, "KEY_" + key): key for key in (*"WSADQERP123", "SPACE")}


def _bind_controls(window, keyboard, camera):
    def on_key(win, key, scancode, action, mods):
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            glfw.set_window_should_close(win, True)
        elif key in _KEYS:
            if action == glfw.PRESS:
                keyboard.press(_KEYS[key])
            elif action == glfw.RELEASE:
                keyboard.release(_KEYS[key])

    def on_focus(win, focused):
        if not focused:
            keyboard.press("SPACE")
            keyboard.paused = True

    def on_scroll(win, dx, dy):
        camera.distance = np.clip(camera.distance * np.exp(-.1 * dy), .6, 12.)

    previous = glfw.get_cursor_pos(window)

    def on_move(win, x, y):
        nonlocal previous
        if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            camera.azimuth -= .3 * (x - previous[0])
            camera.elevation = np.clip(camera.elevation - .3 * (y - previous[1]), -89., -2.)
        previous = (x, y)

    glfw.set_key_callback(window, on_key)
    glfw.set_window_focus_callback(window, on_focus)
    glfw.set_scroll_callback(window, on_scroll)
    glfw.set_cursor_pos_callback(window, on_move)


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


def _draw(window, robot, camera, scene, option, context, keyboard, command):
    width, height = glfw.get_framebuffer_size(window)
    if width == 0 or height == 0:
        return
    rect = mj.MjrRect(0, 0, width, height)
    camera.lookat[:] = (*robot.position[:2], .8)
    mj.mjv_updateScene(robot.model, robot.data, option, None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
    measured = robot.velocity()
    _velocity_arrows(scene, robot, command, measured)
    mj.mjr_render(rect, scene, context)
    status = "FALLEN - R to reset" if robot.fallen else ("PAUSED - P to resume" if keyboard.paused else "RUNNING")
    info = (f"G1    {status}    {robot.data.time:.1f} s    speed {keyboard.speed:.2f} m/s\n"
            "Heading frame    vx    vy    yaw rate  (m/s, m/s, rad/s)\n"
            f"Target  (green)    {command[0]:+.2f}    {command[1]:+.2f}    {command[2]:+.2f}\n"
            f"Actual  (blue)      {measured[0]:+.2f}    {measured[1]:+.2f}    {measured[2]:+.2f}")
    help_text = ("W/S forward/back    A/D strafe    Q/E turn    1/2/3 speed\n"
                 "Space stop    P pause    R reset    Esc quit    Drag orbit    Scroll zoom")
    mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, rect, info, "", context)
    mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT, rect, help_text, "", context)
    glfw.swap_buffers(window)


def run_viewer(robot, policy, keyboard):
    error = "Cannot open a GLFW window. Use a graphical desktop with OpenGL (DISPLAY on Linux) or --headless."
    if not glfw.init():
        raise RuntimeError(error)
    window = context = None
    try:
        window = glfw.create_window(1280, 800, "G1 | Stage 1A | MuJoCo", None, None)
        if not window:
            raise RuntimeError(error)
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        camera = mj.MjvCamera()
        mj.mjv_defaultCamera(camera)
        camera.distance, camera.azimuth, camera.elevation = 3., 55., -13.
        _bind_controls(window, keyboard, camera)
        scene = mj.MjvScene(robot.model, maxgeom=500)
        option = mj.MjvOption()
        context = mj.MjrContext(robot.model, mj.mjtFontScale.mjFONTSCALE_150)
        deadline = time.perf_counter()
        while not glfw.window_should_close(window):
            glfw.poll_events()
            if keyboard.reset:
                robot.reset()
                keyboard.reset = False
            command = keyboard.command()
            if not keyboard.paused and not robot.fallen:
                robot.step(policy(robot.observe(command)))
            _draw(window, robot, camera, scene, option, context, keyboard, command)
            # Keep the policy timestep fixed even when remote rendering is slow.
            deadline = max(deadline + DT, time.perf_counter())
            time.sleep(max(0., deadline - time.perf_counter()))
    finally:
        if context is not None:
            context.free()
        if window:
            glfw.destroy_window(window)
        glfw.terminate()
