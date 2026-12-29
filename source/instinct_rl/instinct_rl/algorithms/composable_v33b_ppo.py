"""V3.3-B changes the terrain and reference only. All A.1 losses carry over."""

from instinct_rl.composable_parkour.v32_checkpoint import migrate_v33a1
from .composable_v33a1_ppo import ComposableV33A1PPO


class ComposableV33BPPO(ComposableV33A1PPO):
    checkpoint_key = "stage3_v33b_version"
    checkpoint_name = "Stage 3 V3.3-B"
    source_fields = ComposableV33A1PPO.source_fields + ("v33a1_source",)

    def import_v33a1(self, state, path):
        return migrate_v33a1(state, path, self)
