"""Keep the V3.3-B objective and distinguish C.2 resume from initial transfer."""

from instinct_rl.composable_parkour.v32_checkpoint import migrate_v33b
from .composable_v33b_ppo import ComposableV33BPPO


class ComposableV33C2PPO(ComposableV33BPPO):
    checkpoint_key = "stage3_v33c2_version"
    checkpoint_name = "Stage 3 V3.3-C.2"
    source_fields = ComposableV33BPPO.source_fields + ("v33b_source",)

    def import_v33b(self, state, path):
        return migrate_v33b(state, path, self)
