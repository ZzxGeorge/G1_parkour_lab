"""Fixed body-frame velocity probes for Stage 2 Play and locomotion evaluation."""

# In "all" mode env_id % len(DIRECTIONS) is stable across independent resets.
DIRECTION_COMMANDS = {
    "stand": (0., 0., 0.),
    "forward": (.8, 0., 0.),
    "backward": (-.5, 0., 0.),
    "side_left": (0., .5, 0.),
    "side_right": (0., -.5, 0.),
    "pivot_left": (0., 0., 1.),
    "pivot_right": (0., 0., -1.),
    "mixed": (.6, .3, .5),
}
DIRECTIONS = tuple(DIRECTION_COMMANDS)
