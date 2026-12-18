"""Small writer adapter for the scalar and text metrics emitted by the runner."""

import os


class WandbWriter:
    def __init__(self, log_dir: str, project: str, config: dict):
        try:
            import wandb
        except ImportError as exc:
            raise ImportError(
                "W&B logging requires the wandb package. Install it with `python -m pip install wandb`."
            ) from exc

        self.run = wandb.init(
            project=project,
            name=os.path.basename(os.path.normpath(log_dir)),
            dir=log_dir,
            config=config,
        )
        self.metrics = {}

    def add_scalar(self, tag, value, global_step):
        # W&B receives one record per training iteration in flush().
        self.metrics[tag] = value.item() if hasattr(value, "item") else value

    def add_text(self, tag, text, global_step):
        self.metrics[tag] = text

    def flush(self, iteration):
        if self.metrics:
            self.run.log(self.metrics, step=iteration, commit=True)
            self.metrics = {}

    def close(self):
        self.run.finish()
