# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
from collections.abc import Sequence
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass
from isaaclab.utils.math import sample_uniform
from isaaclab_assets.robots.crane_two_boom_custom import CRANE_TWO_BOOM_CUSTOM_CFG


@configclass
class CraneTwoBoomEnvCfg(DirectRLEnvCfg):
    decimation = 2
    action_scale = 500.0
    action_space = 1
    observation_space = 4
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)
    robot_cfg: ArticulationCfg = CRANE_TWO_BOOM_CUSTOM_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    cart_dof_name = "slider_to_pedestal"
    wire_dof_name = "boom2_tip_to_load"
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=6.8, replicate_physics=True)
    max_cart_pos: float = 5.0
    max_wire_angle: float = 0.5
    initial_cart_pos_range: list = [-0.5, 0.5]
    initial_wire_angle_range: list = [-0.05, 0.05]
    rew_scale_sway: float = -1.0
    rew_scale_cart: float = -0.1
    rew_scale_alive: float = 1.0
    rew_scale_terminated: float = -2.0
    episode_length_s = 60.0
    enable_disturbance: bool = False
    disturbance_force: float = 2000.0


class CraneTwoBoomEnv(DirectRLEnv):
    cfg: CraneTwoBoomEnvCfg

    def __init__(self, cfg: CraneTwoBoomEnvCfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._cart_dof_idx, _ = self.robot.find_joints(self.cfg.cart_dof_name)
        self._wire_dof_idx, _ = self.robot.find_joints(self.cfg.wire_dof_name)
        self.action_scale = self.cfg.action_scale
        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel
        self.push_left: bool = False
        self.push_right: bool = False
        self.force_on_load: bool = False
        self._disturbance_force: float = self.cfg.disturbance_force
        self._pedestal_body_idx = None
        self._draw = None
        if self.cfg.enable_disturbance:
            self._setup_disturbance()

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["robot"] = self.robot
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = self.action_scale * actions.clone()
        if self.cfg.enable_disturbance:
            self._apply_disturbance()
            self._update_load_indicator()

    def _apply_action(self) -> None:
        self.robot.set_joint_effort_target(self.actions, joint_ids=self._cart_dof_idx)

    def _get_observations(self) -> dict:
        obs = torch.stack(
            [
                self.joint_pos[:, self._wire_dof_idx[0]],
                self.joint_vel[:, self._wire_dof_idx[0]],
                self.joint_pos[:, self._cart_dof_idx[0]],
                self.joint_vel[:, self._cart_dof_idx[0]],
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        wire_angle = self.joint_pos[:, self._wire_dof_idx[0]]
        cart_pos = self.joint_pos[:, self._cart_dof_idx[0]]
        return compute_rewards(
            self.cfg.rew_scale_sway,
            self.cfg.rew_scale_cart,
            self.cfg.rew_scale_alive,
            self.cfg.rew_scale_terminated,
            wire_angle,
            cart_pos,
            self.reset_terminated,
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel

        time_out = self.episode_length_buf >= self.max_episode_length - 1

        out_of_bounds = torch.any(
            torch.abs(self.joint_pos[:, self._cart_dof_idx]) > self.cfg.max_cart_pos, dim=1
        )
        out_of_bounds = out_of_bounds | torch.any(
            torch.abs(self.joint_pos[:, self._wire_dof_idx]) > self.cfg.max_wire_angle, dim=1
        )

        return out_of_bounds, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_pos[:, self._cart_dof_idx] += sample_uniform(
            self.cfg.initial_cart_pos_range[0],
            self.cfg.initial_cart_pos_range[1],
            joint_pos[:, self._cart_dof_idx].shape,
            joint_pos.device,
        )
        joint_pos[:, self._wire_dof_idx] += sample_uniform(
            self.cfg.initial_wire_angle_range[0],
            self.cfg.initial_wire_angle_range[1],
            joint_pos[:, self._wire_dof_idx].shape,
            joint_pos.device,
        )
        joint_vel = self.robot.data.default_joint_vel[env_ids]

        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]

        self.joint_pos[env_ids] = joint_pos
        self.joint_vel[env_ids] = joint_vel

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

    def _setup_disturbance(self):
        """Prepare body indices and debug draw interface (GUI-only; called lazily)."""
        import isaacsim.util.debug_draw._debug_draw as omni_debug_draw  # lazy — GUI only, not headless
        self._pedestal_body_idx, _ = self.robot.find_bodies("pedestal")
        self._load_body_idx, _ = self.robot.find_bodies("load")
        self._draw = omni_debug_draw.acquire_debug_draw_interface()
        print("[CraneTwoBoomEnv] Disturbance ready — Push LEFT / Push RIGHT buttons apply Y-axis force.")

    def _apply_disturbance(self):
        """Apply a lateral disturbance to either the pedestal or the load sphere.

        Target is selected by self.force_on_load (set by the UI checkbox):
            False — pedestal: force injected as joint effort (avoids boom-COM torque)
            True  — load sphere: external wrench at load COM

        push_left  → −Y direction
        push_right → +Y direction
        Both held simultaneously → cancel (no net disturbance).
        """
        if not (self.push_left or self.push_right) or (self.push_left and self.push_right):
            if self.robot.permanent_wrench_composer.active:
                self.robot.permanent_wrench_composer.reset()
            self._draw.clear_lines()
            self._draw.clear_points()
            return

        y_sign = -1.0 if self.push_left else 1.0
        color = [0.0, 0.8, 1.0, 1.0] if self.push_left else [1.0, 0.5, 0.0, 1.0]

        if self.force_on_load:
            if self.robot.permanent_wrench_composer.active:
                self.robot.permanent_wrench_composer.reset()
            load_com_w = self.robot.data.body_com_pos_w[:, self._load_body_idx[0], :]
            forces = torch.zeros(self.num_envs, 1, 3, device=self.device)
            forces[:, 0, 1] = y_sign * self._disturbance_force
            self.robot.permanent_wrench_composer.set_forces_and_torques(
                forces=forces,
                body_ids=self._load_body_idx,
                positions=load_com_w.unsqueeze(1),
                is_global=True,
            )
            self._draw_force(load_com_w, y_sign, color)
        else:
            if self.robot.permanent_wrench_composer.active:
                self.robot.permanent_wrench_composer.reset()
            self.actions[:, 0] += y_sign * self._disturbance_force
            pedestal_com_w = self.robot.data.body_com_pos_w[:, self._pedestal_body_idx[0], :]
            self._draw_force(pedestal_com_w, y_sign, color)

    def _draw_force(self, com_w: torch.Tensor, y_sign: float, color: list[float]):
        """Draw a dot at the body COM and an arrow in the force direction."""
        pts = com_w.cpu()
        ends = pts.clone()
        ends[:, 1] += y_sign * 2.5
        pts_list = pts.tolist()
        ends_list = ends.tolist()
        n = self.num_envs
        self._draw.clear_lines()
        self._draw.clear_points()
        self._draw.draw_points(pts_list, [[1.0, 1.0, 0.0, 1.0]] * n, [20.0] * n)
        self._draw.draw_lines(pts_list, ends_list, [color] * n, [10.0] * n)

    def _update_load_indicator(self):
        """Draw a colour-coded dot at the load sphere COM showing safety status."""
        load_com_w = self.robot.data.body_com_pos_w[:, self._load_body_idx[0], :]

        wire_angle = torch.abs(self.joint_pos[:, self._wire_dof_idx[0]])
        cart_pos = torch.abs(self.joint_pos[:, self._cart_dof_idx[0]])

        colors = []
        for i in range(self.num_envs):
            wa = wire_angle[i].item()
            cp = cart_pos[i].item()
            if wa >= 0.5 or cp >= 4.0:
                colors.append([1.0, 0.0, 0.0, 1.0])
            elif wa >= 0.35 or cp >= 3.0:
                colors.append([1.0, 0.5, 0.0, 1.0])
            else:
                colors.append([0.0, 0.8, 0.0, 1.0])

        self._draw.draw_points(load_com_w.cpu().tolist(), colors, [25.0] * self.num_envs)


@torch.jit.script
def compute_rewards(
    rew_scale_sway: float,
    rew_scale_cart: float,
    rew_scale_alive: float,
    rew_scale_terminated: float,
    wire_angle: torch.Tensor,
    cart_pos: torch.Tensor,
    reset_terminated: torch.Tensor,
) -> torch.Tensor:
    rew_sway = rew_scale_sway * torch.square(wire_angle)
    rew_cart = rew_scale_cart * torch.square(cart_pos)
    rew_alive = rew_scale_alive * (1.0 - reset_terminated.float())
    rew_terminated = rew_scale_terminated * reset_terminated.float()
    return rew_sway + rew_cart + rew_alive + rew_terminated
