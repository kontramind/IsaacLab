# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Anti-sway 2-boom crane on a rail — Direct RL."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Crane-TwoBoom-Direct-v0",
    entry_point=f"{__name__}.crane_two_boom_env:CraneTwoBoomEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.crane_two_boom_env:CraneTwoBoomEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:CraneTwoBoomPPORunnerCfg",
    },
)
