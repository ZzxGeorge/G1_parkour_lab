"""V3.3-A.1 reuses the V3.2.1 loss, supervision, and frozen replay unchanged."""

from instinct_rl.composable_parkour.v32_checkpoint import migrate_v321
from .composable_v321_ppo import ComposableV321PPO


class ComposableV33A1PPO(ComposableV321PPO):
    checkpoint_key = "stage3_v33a1_version"
    checkpoint_name = "Stage 3 V3.3-A.1"
    source_fields = ComposableV321PPO.source_fields + ("v321_source",)

    def import_v321(self, state, path):
        return migrate_v321(state, path, self)
