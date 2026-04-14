# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Interactive play script for Isaac-Crane-TwoBoom-Direct-v0.

Loads a trained policy and runs inference while allowing the user to apply
lateral disturbances to the pedestal via UI buttons (hold to apply).

Usage (run from the IsaacLab repo root)::

    python source/isaaclab_tasks/isaaclab_tasks/direct/crane_two_boom/play_interactive.py \\
        --num_envs 1 [--checkpoint <path>] [--load_run <run_name>]

UI buttons (hold to apply force, release to stop):
    [Push pedestal ← (−Y)]  — lateral -Y force on pedestal
    [Push pedestal → (+Y)]  — lateral +Y force on pedestal

Both buttons held simultaneously cancel each other (no net force).
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# ---------------------------------------------------------------------------
# Argument parsing — must happen before AppLauncher.
# ---------------------------------------------------------------------------
TASK_NAME = "Isaac-Crane-TwoBoom-Direct-v0"

parser = argparse.ArgumentParser(description="Interactive play for Isaac-Crane-TwoBoom-Direct-v0.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to a specific checkpoint file.")
parser.add_argument("--load_run", type=str, default=None, help="Name of the run folder to load from.")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--experiment_name", type=str, default=None, help="Override experiment name for checkpoint search (default: crane_two_boom_anti_sway).")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs after the simulator is up."""

import os
import time
from importlib import metadata

import gymnasium as gym
import omni.ui as ui
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

from isaaclab_tasks.direct.crane_two_boom.crane_two_boom_env import CraneTwoBoomEnv  # noqa: F401


# ---------------------------------------------------------------------------
# UI panel
# ---------------------------------------------------------------------------

def _build_ui(env: CraneTwoBoomEnv):
    """Build a floating omni.ui panel with hold-to-activate disturbance buttons."""
    window = ui.Window("Crane Disturbance", width=380, height=160)
    force_model = ui.SimpleFloatModel(env._disturbance_force)
    target_model = ui.SimpleBoolModel(False)

    with window.frame:
        with ui.VStack(spacing=6, style={"margin": 8}):
            with ui.HStack(spacing=4):
                ui.Label("Force (N):", width=90)
                ui.FloatSlider(model=force_model, min=0.0, max=10000.0)

            with ui.HStack(spacing=6):
                ui.CheckBox(model=target_model, width=20)
                ui.Label(
                    "Apply to load sphere  (unchecked = pedestal)",
                    style={"color": 0xFFCCCCCC, "font_size": 13},
                )

            ui.Label(
                "Hold button to apply force — release to stop.",
                style={"color": 0xFFAAAAAA, "font_size": 13},
            )

            with ui.HStack(spacing=8):
                ui.Button(
                    "Push LEFT (-Y)",
                    height=40,
                    mouse_pressed_fn=lambda x, y, b, m: setattr(env, "push_left", True),
                    mouse_released_fn=lambda x, y, b, m: setattr(env, "push_left", False),
                )
                ui.Button(
                    "Push RIGHT (+Y)",
                    height=40,
                    mouse_pressed_fn=lambda x, y, b, m: setattr(env, "push_right", True),
                    mouse_released_fn=lambda x, y, b, m: setattr(env, "push_right", False),
                )

    def _on_force_changed(model: ui.SimpleFloatModel):
        env._disturbance_force = model.get_value_as_float()

    def _on_target_changed(model: ui.SimpleBoolModel):
        env.force_on_load = model.get_value_as_bool()

    force_model.add_value_changed_fn(_on_force_changed)
    target_model.add_value_changed_fn(_on_target_changed)

    return window, force_model, target_model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra_task_config(TASK_NAME, "rsl_rl_cfg_entry_point")
def main(env_cfg: DirectRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Load a trained policy and run it with interactive pedestal disturbance."""

    env_cfg.enable_disturbance = True
    env_cfg.episode_length_s = 60.0
    env_cfg.initial_cart_pos_range = [0.0, 0.0]
    env_cfg.initial_wire_angle_range = [0.0, 0.0]
    env_cfg.max_cart_pos = 9.0
    env_cfg.robot_cfg.spawn.cart_joint_limit = 9.0
    env_cfg.robot_cfg.spawn.rail_length = 20.0
    env_cfg.robot_cfg.actuators["cart_actuator"].effort_limit_sim = 10000.0
    env_cfg.scene.num_envs = args_cli.num_envs

    if args_cli.experiment_name is not None:
        agent_cfg.experiment_name = args_cli.experiment_name

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Loading experiment from: {log_root_path}")

    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        run_dir = args_cli.load_run if args_cli.load_run is not None else ".*"
        resume_path = get_checkpoint_path(log_root_path, run_dir, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    env = gym.make(TASK_NAME, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    base_env: CraneTwoBoomEnv = env.unwrapped
    base_env.push_left = False
    base_env.push_right = False
    base_env.force_on_load = False

    panel, _force_model, _target_model = _build_ui(base_env)  # noqa: F841 — keep refs alive
    print("[play_interactive] Hold Push ← / Push → to apply disturbance. Checkbox selects pedestal or load target.")

    print(f"[INFO] Loading checkpoint: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=base_env.device)

    policy_nn = runner.alg.get_policy()

    dt = env.unwrapped.step_dt

    obs = env.get_observations()
    _prev_push_state = (False, False)
    while simulation_app.is_running():
        start_time = time.time()

        cur_state = (base_env.push_left, base_env.push_right)
        if cur_state != _prev_push_state:
            print(f"[play_interactive] push_left={base_env.push_left}  push_right={base_env.push_right}")
            _prev_push_state = cur_state

        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if hasattr(policy_nn, "reset"):
                policy_nn.reset(dones)

        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
