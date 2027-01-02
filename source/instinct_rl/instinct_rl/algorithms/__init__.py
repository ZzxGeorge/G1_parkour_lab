# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from .estimator import EstimatorPPO, EstimatorTPPO
from .heterogeneous_dagger import HeterogeneousMultiExpertDagger
from .composable_dagger import ComposableHeightDagger
from .composable_stage2m1 import Stage2M1DAgger
from .composable_depth_dagger import ComposableDepthDagger
from .composable_depth_stage4a1_dagger import ComposableDepthStage4A1Dagger
from .lipschitz import LipschitzPPO
from .ppo import PPO
from .mirror_teacher import MirrorTeacherPPO
from .step35_teacher import Step35TeacherPPO
from .critic_warmup_ppo import CriticWarmupPPO
from .action_keep_ppo import ActionKeepPPO
from .composable_transition_ppo import ComposableTransitionPPO
from .composable_joint_ppo import ComposableJointPPO
from .composable_v3_ppo import ComposableV3PPO
from .composable_v31_ppo import ComposableV31PPO
from .composable_v32_ppo import ComposableV32PPO
from .composable_v321_ppo import ComposableV321PPO
from .composable_v33a1_ppo import ComposableV33A1PPO
from .composable_v33b_ppo import ComposableV33BPPO
from .composable_v33c2_ppo import ComposableV33C2PPO
from .composable_stage3m1_ppo import ComposableStage3M1PPO
from .composable_depth_stage5a_ppo import ComposableDepthStage5APPO
from .composable_depth_stage5a1_ppo import ComposableDepthStage5A1PPO
from .tppo import TPPO
from .vae_distill import VaeDistill
from .vae_ppo_distill import MultiTeacherVaePpoDistill, VaePpoDistill
from .wasabi import WasabiAlgoMixin, WasabiPPO
from .omni_loco_amp import OmniLocoAmpPPO
from .omni_loco_amp_fusion import OmniLocoAmpFusionPPO


class WasabiEstimatorPPO(WasabiAlgoMixin, EstimatorPPO):
    """Considering wasabi/discriminator update is outside of the PPO loss and update, we inherit
    WasabiAlgoMixin before EstimatorMixin.
    """

    pass


__all__ = [
    "PPO",
    "MirrorTeacherPPO",
    "Step35TeacherPPO",
    "CriticWarmupPPO",
    "ActionKeepPPO",
    "ComposableTransitionPPO",
    "ComposableJointPPO",
    "ComposableV3PPO",
    "ComposableV31PPO",
    "ComposableV32PPO",
    "ComposableV321PPO",
    "ComposableV33A1PPO",
    "ComposableV33BPPO",
    "ComposableV33C2PPO",
    "ComposableStage3M1PPO",
    "ComposableDepthStage5APPO",
    "ComposableDepthStage5A1PPO",
    "TPPO",
    "EstimatorPPO",
    "EstimatorTPPO",
    "HeterogeneousMultiExpertDagger",
    "ComposableHeightDagger",
    "Stage2M1DAgger",
    "ComposableDepthDagger",
    "ComposableDepthStage4A1Dagger",
    "LipschitzPPO",
    "VaeDistill",
    "VaePpoDistill",
    "MultiTeacherVaePpoDistill",
    "WasabiPPO",
    "OmniLocoAmpPPO",
    "OmniLocoAmpFusionPPO",
    "WasabiEstimatorPPO",
]
