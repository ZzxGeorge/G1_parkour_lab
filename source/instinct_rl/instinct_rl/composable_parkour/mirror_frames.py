"""Coordinate metadata for Stage 1B.2 training, resumption and comparison."""


def configure_frame(cfg, requested=None, state=None):
    """A saved policy and its normalization statistics require the same pelvis frame."""
    fields = cfg if isinstance(cfg, dict) else vars(cfg)
    if state is None:
        frame = requested or fields.get("coordinate_frame", "edge")
    else:
        frame = state.get("coordinate_frame", "edge")
        if requested is not None and requested != frame:
            raise ValueError(f"Checkpoint uses coordinate_frame={frame}, requested {requested}.")
        # Pre-ablation v2 teachers observed the link origin velocity. Keep their
        # original inputs even when a resumed run saves another checkpoint.
        fields["legacy_link_velocity"] = state.get("legacy_link_velocity", "coordinate_frame" not in state)
    if frame not in ("global", "object", "edge"):
        raise ValueError(f"Unknown Climb58 coordinate_frame: {frame!r}")
    fields["coordinate_frame"] = frame
    return frame
