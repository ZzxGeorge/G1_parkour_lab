"""A small GLFW window for live keyboard limits, sharing the viewer's event loop."""

import glfw
import mujoco as mj


WIDTH, HEIGHT = 380, 394
_LEFT, _RIGHT = 24, WIDTH - 24
_TRACKS = (110, 204, 298)
_RESTORE = (WIDTH - 110, 14, 90, 30)
_ROWS = (
    ("X    Forward / back", "W / S", "m/s", (.22, .83, .66)),
    ("Y    Strafe", "A / D", "m/s", (.34, .70, 1.)),
    ("Z    Yaw rate", "Q / E", "rad/s", (1., .71, .35)),
)
_BG = (.06, .08, .115)
_SURFACE = (.12, .155, .205)
_TEXT = (.94, .96, .99)
_MUTED = (.66, .72, .80)


class LimitsPanel:
    def __init__(self, main, keyboard):
        self.main = main
        self.keyboard = keyboard
        self.drag = None
        self.last_drawn = None
        glfw.window_hint(glfw.FOCUSED, glfw.FALSE)
        glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)
        self.window = glfw.create_window(WIDTH, HEIGHT, "G1 | Command limits", None, None)
        glfw.default_window_hints()
        if not self.window:
            raise RuntimeError("Cannot open the GLFW command limits window.")
        # Each window owns its GL objects. The panel only needs fonts, not a
        # second upload of the G1 meshes and textures.
        glfw.make_context_current(self.window)
        try:
            glfw.swap_interval(0)
            self.context = mj.MjrContext(mj.MjModel.from_xml_string("<mujoco/>"), mj.mjtFontScale.mjFONTSCALE_100)
        except Exception:
            glfw.destroy_window(self.window)
            raise
        finally:
            glfw.make_context_current(main)
        glfw.set_mouse_button_callback(self.window, self._click)
        glfw.set_cursor_pos_callback(self.window, self._move)
        glfw.set_scroll_callback(self.window, self._scroll)
        glfw.set_window_refresh_callback(self.window, self._refresh)

    def _refresh(self, window):
        self.last_drawn = None

    def toggle(self):
        self.drag = None
        if glfw.get_window_attrib(self.window, glfw.VISIBLE):
            glfw.hide_window(self.window)
            glfw.focus_window(self.main)
        else:
            self.last_drawn = None
            glfw.show_window(self.window)

    def _click(self, window, button, action, mods):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        self.drag = None
        if action == glfw.PRESS:
            x, y = glfw.get_cursor_pos(window)
            left, top, width, height = _RESTORE
            if left <= x <= left + width and top <= y <= top + height:
                self.keyboard.restore_limits()
            elif _LEFT - 8 <= x <= _RIGHT + 8:
                for index, track in enumerate(_TRACKS):
                    if abs(y - track) <= 14:
                        self.drag = index
                        self._move(window, x, y)
                        break

    def _move(self, window, x, y):
        if self.drag is not None:
            fraction = (x - _LEFT) / (_RIGHT - _LEFT)
            self.keyboard.set_limit(self.drag, self.keyboard.max_limits[self.drag] * fraction)

    def _scroll(self, window, dx, dy):
        _, y = glfw.get_cursor_pos(window)
        for index, track in enumerate(_TRACKS):
            if abs(y - track) <= 43:
                self.keyboard.set_limit(index, self.keyboard.limits[index] + .01 * dy)
                break

    def draw(self):
        if not glfw.get_window_attrib(self.window, glfw.VISIBLE):
            return
        w, h = glfw.get_framebuffer_size(self.window)
        state = (w, h, *self.keyboard.limits)
        if not w or not h or self.last_drawn == state:
            return
        glfw.make_context_current(self.window)
        try:
            self._paint(w, h)
            glfw.swap_buffers(self.window)
            self.last_drawn = state
        finally:
            glfw.make_context_current(self.main)

    def _paint(self, w, h):
        # Mouse events are in top-left window coordinates. MuJoCo rectangles
        # use bottom-left framebuffer pixels, including on high-DPI monitors.
        def box(x, y, width, height, bg, label=None, fg=_TEXT):
            rect = mj.MjrRect(round(x * w / WIDTH), round((HEIGHT - y - height) * h / HEIGHT),
                              round(width * w / WIDTH), round(height * h / HEIGHT))
            if label is None:
                mj.mjr_rectangle(rect, *bg, 1.)
            else:
                mj.mjr_label(rect, mj.mjtFont.mjFONT_NORMAL, label, *bg, 1., *fg, self.context)

        box(0, 0, WIDTH, HEIGHT, _BG)
        box(16, 14, 150, 30, _BG, "COMMAND LIMITS")
        box(*_RESTORE, _SURFACE, "Restore")
        for (name, keys, unit, color), y, value, maximum in zip(
                _ROWS, _TRACKS, self.keyboard.limits, self.keyboard.max_limits):
            box(_LEFT, y - 50, _RIGHT - _LEFT, 1, _SURFACE)
            box(_LEFT, y - 37, 46, 23, _SURFACE, keys, color)
            box(_LEFT + 50, y - 37, 148, 23, _BG, name)
            box(_RIGHT - 108, y - 37, 108, 23, _BG, f"{value:.2f} {unit}", color)
            knob = round((_RIGHT - _LEFT) * value / maximum)
            box(_LEFT, y - 3, _RIGHT - _LEFT, 6, _SURFACE)
            if knob:
                box(_LEFT, y - 3, knob, 6, color)
            box(_LEFT + knob - 5, y - 9, 10, 18, color)
            box(_LEFT - 5, y + 13, 20, 18, _BG, "0", _MUTED)
            box(_RIGHT - 36, y + 13, 40, 18, _BG, f"{maximum:.2f}", _MUTED)
        box(0, HEIGHT - 42, WIDTH, 42, _SURFACE, "Drag or scroll to adjust     L  Hide", _MUTED)

    def close(self):
        glfw.make_context_current(self.window)
        self.context.free()
        glfw.make_context_current(self.main)
        glfw.destroy_window(self.window)
