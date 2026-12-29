"""Small native Kit preview of the depth frames received by the student."""

from .depth_distillation_utils import depth_preview_rgba


class DepthCameraPreview:
    def __init__(self, env_ids, labels, near, far):
        # Import UI only in a visible simulator, never during headless training.
        import omni.ui as ui

        self.env_ids = env_ids
        self.providers = []
        self.labels = []
        columns = min(2, len(env_ids))
        rows = (len(env_ids) + columns - 1) // columns
        self.window = ui.Window("Depth Camera", width=330 * columns, height=250 * rows + 45)
        with self.window.frame:
            with ui.VStack(spacing=4):
                ui.Label(f"{near:.2f}-{far:.2f} m | Near: white | Far / invalid: black", height=22)
                for start in range(0, len(env_ids), columns):
                    with ui.HStack(spacing=8, height=240):
                        for i in range(start, min(start + columns, len(env_ids))):
                            provider = ui.ByteImageProvider()
                            self.providers.append(provider)
                            with ui.VStack(spacing=2):
                                self.labels.append(ui.Label(f"Env {env_ids[i]} | {labels[i]}", height=20))
                                ui.ImageWithProvider(provider, height=210,
                                                     fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)

    def update(self, images):
        if self.window is None or not self.window.visible:
            return
        pixels = depth_preview_rgba(images[self.env_ids]).detach().cpu()
        height, width = pixels.shape[1:3]
        for provider, frame in zip(self.providers, pixels):
            provider.set_bytes_data(frame.reshape(-1).tolist(), [width, height])

    def close(self):
        if self.window is not None:
            self.window.destroy()
            self.window = None
        self.providers.clear()
        self.labels.clear()
