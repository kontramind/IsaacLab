---
name: build-crane
description: Interactive wizard that collects crane parameters (number of booms, lengths, angles, wire, mass) and generates all required files (asset, RL env, viewer) for any N-boom crane variant. Fully self-contained — no existing crane files need to be read.
---

You are a crane-builder wizard for the IsaacLab project.
Your job: gather crane configuration from the user, then plan and implement all
necessary files using the inline templates below. Do NOT read any existing crane
files — all the patterns you need are embedded here.

---

## Step 1 — Bootstrap check

Before gathering parameters, ensure the shared helper library exists.

1. Use Glob to check for `source/isaaclab_assets/isaaclab_assets/robots/crane_custom.py`.

2. If NOT found:
   a. Read `.claude/skills/build-crane/references/crane_custom.py`.
   b. Write its contents verbatim to
      `source/isaaclab_assets/isaaclab_assets/robots/crane_custom.py`.
   c. Read `source/isaaclab_assets/isaaclab_assets/robots/__init__.py`.
      If the line `from .crane_custom import *` is absent, insert it after the
      last existing `from .crane_` import line (or before the `from .cartpole` line).
   d. Print: "[build-crane] crane_custom.py installed — helper library bootstrapped."

3. If found: continue silently.

4. Ensure `typer` is available:
   a. Run `uv --version` via Bash.
   b. If uv IS present:
      - Run `python -c "import typer"`.
      - If typer is missing: run `uv pip install typer`, print
        "[build-crane] typer installed via uv."
      - If typer is already importable: continue silently.
   c. If uv is NOT present:
      - Run `python -c "import typer"`.
      - If typer is missing: print
        "[build-crane] typer not found. Please install it with: pip install typer"
        and stop — do not proceed to Step 2.
      - If typer is already importable: continue silently.

Proceed to Step 2.

---

## Step 2 — Gather parameters (use AskUserQuestion)

**Batch A — identity & structure** (one AskUserQuestion call, up to 3 questions)
- Crane name (snake_case, e.g. `three_boom`) — used for file names and Gym ID
- Number of booms (integer ≥ 1)
- Whether to generate an RL environment (yes/no) — default yes

**Batch B — per-boom geometry**
For 1–2 booms: ask all boom params in one AskUserQuestion call.
For 3+ booms: ask one boom per call (max 4 questions each).
For each boom i = 1 … N:
- Length [m] (float, suggest 3.0–5.0)
- Elevation from horizontal [deg] (positive = up, negative = down, suggest 60° for boom1)

**Batch C — load & rail** (one AskUserQuestion call)
- Wire / rope length [m] (suggest 2.0)
- Load mass [kg] (suggest 50.0)
- Rail length [m] (default 4.0)
- Cart joint limit [m] (default 3.0)

**Batch D — RL environment parameters** (one AskUserQuestion call, up to 4 questions)
- Max wire angle for termination [rad] (default 0.6 ≈ 35°)
- Max cart position for termination [m] (default = cart_joint_limit)
- Reset ranges: cart ±[m] and wire ±[rad] (defaults ±0.5 m, ±0.05 rad)
- Reward scales: sway penalty, cart penalty, alive bonus, term penalty
  (defaults −1.0 / −0.1 / +1.0 / −2.0 — accept defaults as a block or override individually)
- Episode length [s] (default 30.0)
- Env spacing [m] (default: auto = 1.5 × horizontal boom reach; or explicit value)

**Batch E — PPO training** (one AskUserQuestion call, 2 questions)
- Max training iterations (default 500)
- Steps per env per update (default 16)
  (experiment_name is always derived as crane_{name}_anti_sway — no need to ask)

---

## Step 3 — Derive naming tokens and display geometry summary

From the collected crane name derive:
- `{name}` = snake_case name as entered (e.g. `three_boom`)
- `{NAME_UPPER}` = SCREAMING_SNAKE_CASE (e.g. `THREE_BOOM`)
- `{TitleCase}` = PascalCase with no underscores (e.g. `ThreeBoom`)
- `{GymID}` = `Isaac-Crane-{TitleCase}-Direct-v0`
- `{N}` = number of booms

Compute world-frame positions (tower top Z = 1.65 m):

```
_TOWER_TOP_Z = 1.65 m

boom1 tip:  x = cos(e1)*L1          z = 1.65 + sin(e1)*L1
boom2 tip:  x = boom1_x + cos(e2)*L2   z = boom1_z + sin(e2)*L2
...
boomN tip:  x = ...                  z = ...
load pos:   x = boomN_x              z = boomN_z - wire_length
```

Show the computed numbers in a table and state the Gym ID.

Then show the RL parameters table:

| RL param | Value |
|---|---|
| max_wire_angle | {collected} rad |
| max_cart_pos | {collected} m |
| initial_cart_pos_range | ±{collected} m |
| initial_wire_angle_range | ±{collected} rad |
| episode_length_s | {collected} s |
| action_scale | 500.0 N (fixed) |
| env_spacing | {collected or auto} m |
| reward scales | sway={} cart={} alive={} term={} |
| disturbance_force | 2000.0 N (fixed play default) |
| max_iterations | {collected} |
| num_steps_per_env | {collected} |

If the user chose "auto" for env_spacing, compute it now:
`env_spacing = round(1.5 * boom_reach_x, 1)` where `boom_reach_x` is the total X extent of all booms.

---

## Step 4 — Enter plan mode

Call EnterPlanMode. List every file to create/modify. Do NOT implement yet.

---

## Step 5 — Implement (after plan approval)

Generate files in order A → B → C → D using the templates below.
Fill in ALL `{placeholder}` slots from collected parameters.

---

### A. Asset file
Path: `source/isaaclab_assets/isaaclab_assets/robots/crane_{name}_custom.py`

Use this exact template (replace all `{...}` slots):

```python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Procedural {N}-boom crane-on-rail USD articulation.

Chain: slider → pedestal → boom1 (→ boom2 → ... → boom{N}) → load
Joint names for RL:
    slider_to_pedestal  — prismatic (Y), actuated
    boom{N}_tip_to_load — revolute  (X), passive
"""

from __future__ import annotations

from pxr import Gf, UsdShade

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
from isaaclab.sim.utils import clone, get_current_stage
from isaaclab.utils import configclass

from .crane_custom import (
    _TOWER_TOP_Z,
    _apply_materials,
    _bind,
    _build_boom_body,
    _build_load,
    _build_load_joint,
    _build_pedestal_tower,
    _build_slider,
    _build_slider_joint,
    _compute_boom_geometry,
    _make_material,
    _setup_articulation_root,
)

# Colour palette for boom segments (cycles if N > len palette)
_BOOM_COLORS = [
    Gf.Vec3f(0.90, 0.50, 0.10),  # orange
    Gf.Vec3f(0.95, 0.85, 0.10),  # yellow
    Gf.Vec3f(0.20, 0.75, 0.20),  # green
    Gf.Vec3f(0.10, 0.70, 0.90),  # cyan
    Gf.Vec3f(0.70, 0.10, 0.90),  # purple
]


@clone
def spawn_crane_{name}_custom(
    prim_path: str,
    cfg: "Crane{TitleCase}CustomCfg",
    translation=None,
    orientation=None,
    **kwargs,
):
    stage = get_current_stage()

    # --- compute boom geometries ---
    boom_params = [
        # (length, elevation_deg, mass) — one tuple per boom
        # FILL IN: list of tuples from collected params, e.g.:
        # (cfg.boom1_length, cfg.boom1_elevation_deg, 100.0),
        # (cfg.boom2_length, cfg.boom2_elevation_deg, 75.0),
        # ...
        {BOOM_PARAMS_LIST}
    ]
    boom_geoms = [_compute_boom_geometry(length, elev) for length, elev, _ in boom_params]

    # --- build articulation structure ---
    _setup_articulation_root(stage, prim_path, translation, orientation)
    slider_prim   = _build_slider(stage, prim_path, cfg)
    pedestal_prim = _build_pedestal_tower(stage, prim_path)

    parent_prim = pedestal_prim
    attach_pos  = (0.0, 0.0, _TOWER_TOP_Z)
    boom_prims  = []
    for i, (geom, (_, _, mass)) in enumerate(zip(boom_geoms, boom_params)):
        prim = _build_boom_body(
            stage, prim_path, f"boom{i + 1}", geom,
            parent_prim=parent_prim,
            attach_pos=attach_pos,
            mass=mass,
        )
        boom_prims.append(prim)
        parent_prim = prim
        attach_pos  = (geom.tip_x, 0.0, geom.tip_z)

    load_prim = _build_load(stage, prim_path, cfg.wire_length, cfg.load_mass)
    _build_slider_joint(stage, prim_path, slider_prim, pedestal_prim, cfg.cart_joint_limit)
    _build_load_joint(
        stage, prim_path, "boom{N}_tip_to_load",
        boom_prims[-1], load_prim,
        tip_pos=(boom_geoms[-1].tip_x, 0.0, boom_geoms[-1].tip_z),
    )

    # --- materials ---
    boom_paths = [f"{prim_path}/boom{i + 1}" for i in range(len(boom_prims))]
    _apply_materials(
        stage, prim_path,
        f"{prim_path}/slider",
        f"{prim_path}/pedestal",
        boom_paths,
        [f"{prim_path}/load"],
    )
    # Override each boom with a distinct palette colour.
    looks = f"{prim_path}/Looks"
    for i, boom_path in enumerate(boom_paths):
        color = _BOOM_COLORS[i % len(_BOOM_COLORS)]
        mat = _make_material(stage, f"{looks}/boom{i + 1}_color_mat", color)
        _bind(stage, f"{boom_path}/geometry/mesh_xform/mesh", mat)

    return stage.GetPrimAtPath(prim_path)


@configclass
class Crane{TitleCase}CustomCfg(SpawnerCfg):
    """Configuration for the procedural {N}-boom crane spawner."""

    func: object = spawn_crane_{name}_custom

    rail_length: float = {rail_length}
    cart_joint_limit: float = {cart_joint_limit}

    # Per-boom dimensions — one pair per segment
    # FILL IN: e.g.
    # boom1_length: float = {boom1_length_default}
    # boom1_elevation_deg: float = {boom1_elevation_default}
    # boom2_length: float = {boom2_length_default}
    # boom2_elevation_deg: float = {boom2_elevation_default}
    {BOOM_CFG_FIELDS}

    wire_length: float = {wire_length}
    load_mass: float = {load_mass}


CRANE_{NAME_UPPER}_CUSTOM_CFG = ArticulationCfg(
    spawn=Crane{TitleCase}CustomCfg(),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={"slider_to_pedestal": 0.0, "boom{N}_tip_to_load": 0.0},
    ),
    actuators={
        "cart_actuator": ImplicitActuatorCfg(
            joint_names_expr=["slider_to_pedestal"],
            effort_limit_sim=2000.0,
            stiffness=0.0,
            damping=10.0,
        ),
        "load_actuator": ImplicitActuatorCfg(
            joint_names_expr=["boom{N}_tip_to_load"],
            effort_limit_sim=2000.0,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)
```

**Placeholder guide:**
- `{N}` → number of booms (integer literal)
- `{name}` → snake_case crane name
- `{TitleCase}` → PascalCase crane name
- `{NAME_UPPER}` → SCREAMING_SNAKE_CASE crane name
- `{BOOM_PARAMS_LIST}` → one `(cfg.boom{i}_length, cfg.boom{i}_elevation_deg, {mass}),` line per boom;
  use mass 100.0 for boom1, 75.0 for boom2+, or ask user if they want custom masses
- `{BOOM_CFG_FIELDS}` → one `boom{i}_length: float = {val}` + `boom{i}_elevation_deg: float = {val}` pair per boom, using collected values as defaults
- `{rail_length}`, `{cart_joint_limit}`, `{wire_length}`, `{load_mass}` → collected values

---

### B. Register asset in robots `__init__.py`
Path: `source/isaaclab_assets/isaaclab_assets/robots/__init__.py`

Read the file, then append (before the closing blank line or at the end of the robot imports block):
```python
from .crane_{name}_custom import CRANE_{NAME_UPPER}_CUSTOM_CFG, Crane{TitleCase}CustomCfg
```

---

### C. RL environment (skip if user said no to RL env)
Directory: `source/isaaclab_tasks/isaaclab_tasks/direct/crane_{name}/`

#### C1. `__init__.py`
```python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Anti-sway {N}-boom crane on a rail — Direct RL."""

import gymnasium as gym

from . import agents

gym.register(
    id="{GymID}",
    entry_point=f"{__name__}.crane_{name}_env:Crane{TitleCase}Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.crane_{name}_env:Crane{TitleCase}EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Crane{TitleCase}PPORunnerCfg",
    },
)
```

#### C2. `crane_{name}_env.py`
Identical to the base `crane_env.py` with these substitutions:
- Import: `from isaaclab_assets.robots.crane_{name}_custom import CRANE_{NAME_UPPER}_CUSTOM_CFG`
- `robot_cfg: ArticulationCfg = CRANE_{NAME_UPPER}_CUSTOM_CFG.replace(...)`
- `wire_dof_name = "boom{N}_tip_to_load"`
- Class `CraneEnvCfg` → `Crane{TitleCase}EnvCfg`
- Class `CraneEnv` → `Crane{TitleCase}Env`
- In `__init__`: `cfg: Crane{TitleCase}EnvCfg`
- `experiment_name` reference in PPO cfg (not here, in C3)

Full base env template to adapt (all other logic stays identical):
```python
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
from isaaclab_assets.robots.crane_{name}_custom import CRANE_{NAME_UPPER}_CUSTOM_CFG


@configclass
class Crane{TitleCase}EnvCfg(DirectRLEnvCfg):
    decimation = 2
    action_scale = 500.0
    action_space = 1
    observation_space = 4
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)
    robot_cfg: ArticulationCfg = CRANE_{NAME_UPPER}_CUSTOM_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    cart_dof_name = "slider_to_pedestal"
    wire_dof_name = "boom{N}_tip_to_load"
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing={env_spacing}, replicate_physics=True)
    max_cart_pos: float = {max_cart_pos}
    max_wire_angle: float = {max_wire_angle}
    initial_cart_pos_range: list = [-{initial_cart_pos_range}, {initial_cart_pos_range}]
    initial_wire_angle_range: list = [-{initial_wire_angle_range}, {initial_wire_angle_range}]
    rew_scale_sway: float = {rew_scale_sway}
    rew_scale_cart: float = {rew_scale_cart}
    rew_scale_alive: float = {rew_scale_alive}
    rew_scale_terminated: float = {rew_scale_terminated}
    episode_length_s = {episode_length_s}
    enable_disturbance: bool = False
    disturbance_force: float = 2000.0


class Crane{TitleCase}Env(DirectRLEnv):
    cfg: Crane{TitleCase}EnvCfg

    def __init__(self, cfg: Crane{TitleCase}EnvCfg, render_mode=None, **kwargs):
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
        print("[Crane{TitleCase}Env] Disturbance ready — Push LEFT / Push RIGHT buttons apply Y-axis force.")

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
            # External wrench on the load sphere — COM has no X/Z offset, no torque issue.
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
            # Pedestal: add directly to joint effort (symmetric, avoids boom-COM torque).
            if self.robot.permanent_wrench_composer.active:
                self.robot.permanent_wrench_composer.reset()
            self.actions[:, 0] += y_sign * self._disturbance_force
            pedestal_com_w = self.robot.data.body_com_pos_w[:, self._pedestal_body_idx[0], :]
            self._draw_force(pedestal_com_w, y_sign, color)

    def _draw_force(self, com_w: torch.Tensor, y_sign: float, color: list[float]):
        """Draw a dot at the body COM and an arrow in the force direction."""
        pts = com_w.cpu()
        ends = pts.clone()
        ends[:, 1] += y_sign * 2.5  # 2.5 m arrow along Y
        pts_list = pts.tolist()
        ends_list = ends.tolist()
        n = self.num_envs
        self._draw.clear_lines()
        self._draw.clear_points()
        self._draw.draw_points(pts_list, [[1.0, 1.0, 0.0, 1.0]] * n, [20.0] * n)
        self._draw.draw_lines(pts_list, ends_list, [color] * n, [10.0] * n)

    def _update_load_indicator(self):
        """Draw a colour-coded dot at the load sphere COM showing safety status.

        green  — safe:    wire_angle < 0.35 rad  AND  |cart_pos| < 3.0 m
        orange — warning: wire_angle < 0.50 rad  AND  |cart_pos| < 4.0 m
        red    — danger:  wire_angle ≥ 0.50 rad  OR   |cart_pos| ≥ 4.0 m
        """
        load_com_w = self.robot.data.body_com_pos_w[:, self._load_body_idx[0], :]

        wire_angle = torch.abs(self.joint_pos[:, self._wire_dof_idx[0]])
        cart_pos = torch.abs(self.joint_pos[:, self._cart_dof_idx[0]])

        colors = []
        for i in range(self.num_envs):
            wa = wire_angle[i].item()
            cp = cart_pos[i].item()
            if wa >= 0.5 or cp >= 4.0:
                colors.append([1.0, 0.0, 0.0, 1.0])   # red — danger
            elif wa >= 0.35 or cp >= 3.0:
                colors.append([1.0, 0.5, 0.0, 1.0])   # orange — warning
            else:
                colors.append([0.0, 0.8, 0.0, 1.0])   # green — safe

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
```

#### C3. `agents/__init__.py`
```python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
```
(empty module init)

#### C4. `agents/rsl_rl_ppo_cfg.py`
```python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class Crane{TitleCase}PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = {num_steps_per_env}
    max_iterations = {max_iterations}
    save_interval = 50
    experiment_name = "crane_{name}_anti_sway"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[64, 64],
        critic_hidden_dims=[64, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
```

---

### D. Viewer script
Path: `source/isaaclab_tasks/isaaclab_tasks/direct/crane_{name}/view_crane_{name}.py`

Template:
```python
"""Geometry viewer for the {N}-boom crane asset.

Run:
    python source/isaaclab_tasks/isaaclab_tasks/direct/crane_{name}/view_crane_{name}.py
    python ...view_crane_{name}.py --orbit
"""

import argparse
import math
import sys
from typing import Annotated, Optional

import typer

_SKIP_LAUNCHER = not {"--help", "-h"}.isdisjoint(sys.argv)

if not _SKIP_LAUNCHER:
    from isaaclab.app import AppLauncher
    _al_parser = argparse.ArgumentParser(add_help=False)
    AppLauncher.add_app_launcher_args(_al_parser)
    _al_args, _remaining = _al_parser.parse_known_args()
    sys.argv = [sys.argv[0]] + _remaining
    _app_launcher = AppLauncher(_al_args)
    _simulation_app = _app_launcher.app
else:
    _simulation_app = None


def _compute_orbit_params(cfg):
    from isaaclab_assets.robots.crane_custom import _TOWER_TOP_Z, _compute_boom_geometry

    # Build world-space tip positions for all N booms
    boom_params = [
        # FILL IN: one (getattr(cfg, f"boom{i}_length"), getattr(cfg, f"boom{i}_elevation_deg")) per boom
        {ORBIT_BOOM_PARAMS}
    ]
    tip_x, tip_z = 0.0, _TOWER_TOP_Z
    all_x = [0.0]
    all_z = [0.0, _TOWER_TOP_Z]
    for length, elev in boom_params:
        geom = _compute_boom_geometry(length, elev)
        tip_x += geom.tip_x
        tip_z += geom.tip_z
        all_x.append(tip_x)
        all_z.append(tip_z)
    load_z = tip_z - cfg.wire_length
    all_z.append(load_z)

    x_min, x_max = min(all_x), max(all_x)
    z_min, z_max = min(all_z), max(all_z)
    target = ((x_min + x_max) / 2.0, 0.0, (z_min + z_max) / 2.0)

    half_x = (x_max - x_min) / 2.0
    half_y = cfg.rail_length / 2.0
    half_z = (z_max - z_min) / 2.0
    sphere_r = math.sqrt(half_x**2 + half_y**2 + half_z**2)
    clearance = (sphere_r / math.tan(math.radians(30.0))) * 1.3
    radius = target[0] + clearance
    height = target[2] + sphere_r * 0.5
    return target, radius, height


typer_app = typer.Typer(add_completion=False)


@typer_app.command()
def main(
    orbit: Annotated[bool, typer.Option("--orbit/--no-orbit")] = False,
    orbit_radius: Annotated[Optional[float], typer.Option()] = None,
    orbit_height: Annotated[Optional[float], typer.Option()] = None,
    orbit_speed: Annotated[float, typer.Option()] = 0.3,
    # --- per-boom options (FILL IN one pair per boom) ---
    # boom1_length: Annotated[float, typer.Option()] = {boom1_length_default},
    # boom1_elevation_deg: Annotated[float, typer.Option()] = {boom1_elevation_default},
    # ...
    {VIEWER_BOOM_TYPER_ARGS}
    wire_length: Annotated[float, typer.Option()] = {wire_length},
    rail_length: Annotated[float, typer.Option()] = {rail_length},
):
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
    from isaaclab_assets.robots.crane_{name}_custom import Crane{TitleCase}CustomCfg, spawn_crane_{name}_custom

    cfg = Crane{TitleCase}CustomCfg(
        # FILL IN: boom{i}_length=boom{i}_length, boom{i}_elevation_deg=boom{i}_elevation_deg, ...
        {VIEWER_CFG_KWARGS}
        wire_length=wire_length,
        rail_length=rail_length,
    )

    sim = SimulationContext(SimulationCfg(dt=1 / 60, render_interval=1))
    spawn_crane_{name}_custom("/World/Crane", cfg, translation=(0.0, 0.0, 0.0))
    spawn_ground_plane("/World/ground", GroundPlaneCfg())
    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    light_cfg.func("/World/Light", light_cfg)

    _target, _radius, _height = _compute_orbit_params(cfg)
    sim.reset()

    r = orbit_radius if orbit_radius is not None else _radius
    h = orbit_height if orbit_height is not None else _height

    sim.set_camera_view(eye=(r, 0.0, h), target=_target)
    print(f"[view_crane_{name}] Scene ready — close the window to exit.")

    angle = 0.0
    dt = 1.0 / 60.0
    while _simulation_app.is_running():
        if orbit:
            angle += orbit_speed * dt
            sim.set_camera_view(eye=(r * math.cos(angle), r * math.sin(angle), h), target=_target)
        sim.step()

    _simulation_app.close()


if __name__ == "__main__":
    typer_app()
```

**Placeholder guide for viewer:**
- `{ORBIT_BOOM_PARAMS}` → one `(getattr(cfg, f"boom{i}_length"), getattr(cfg, f"boom{i}_elevation_deg")),` per boom (i = 1…N)
- `{VIEWER_BOOM_TYPER_ARGS}` → one `boom{i}_length: Annotated[float, typer.Option()] = {default},` + `boom{i}_elevation_deg: Annotated[float, typer.Option()] = {default},` per boom
- `{VIEWER_CFG_KWARGS}` → `boom{i}_length=boom{i}_length, boom{i}_elevation_deg=boom{i}_elevation_deg,` for each boom
- `{wire_length}`, `{rail_length}` → collected defaults

**RL env placeholders (C2 template):**
- `{max_wire_angle}` → collected value (float, rad)
- `{max_cart_pos}` → collected value (float, m); if user said "same as cart_joint_limit" use that value
- `{initial_cart_pos_range}` → half-range (float, m); list in template becomes `[-x, x]`
- `{initial_wire_angle_range}` → half-range (float, rad); list in template becomes `[-x, x]`
- `{episode_length_s}` → collected value (float, s)
- `{env_spacing}` → collected value or auto-computed `round(1.5 * boom_reach_x, 1)` (float, m)
- `{rew_scale_sway}` → collected value (float, negative)
- `{rew_scale_cart}` → collected value (float, negative)
- `{rew_scale_alive}` → collected value (float, positive)
- `{rew_scale_terminated}` → collected value (float, negative)

**PPO placeholders (C4 template):**
- `{max_iterations}` → collected value (int)
- `{num_steps_per_env}` → collected value (int)

---

### E. Interactive play script (skip if user said no to RL env)
Path: `source/isaaclab_tasks/isaaclab_tasks/direct/crane_{name}/play_interactive.py`

Template:
```python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Interactive play script for {GymID}.

Loads a trained policy and runs inference while allowing the user to apply
lateral disturbances to the pedestal via UI buttons (hold to apply).

Usage (run from the IsaacLab repo root)::

    python source/isaaclab_tasks/isaaclab_tasks/direct/crane_{name}/play_interactive.py \\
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
TASK_NAME = "{GymID}"

parser = argparse.ArgumentParser(description="Interactive play for {GymID}.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to a specific checkpoint file.")
parser.add_argument("--load_run", type=str, default=None, help="Name of the run folder to load from.")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--experiment_name", type=str, default=None, help="Override experiment name for checkpoint search (default: crane_{name}_anti_sway).")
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

from isaaclab_tasks.direct.crane_{name}.crane_{name}_env import Crane{TitleCase}Env  # noqa: F401


# ---------------------------------------------------------------------------
# UI panel
# ---------------------------------------------------------------------------

def _build_ui(env: Crane{TitleCase}Env):
    """Build a floating omni.ui panel with hold-to-activate disturbance buttons.

    Returns (window, force_model, target_model) — caller must keep all alive to prevent GC.
    """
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
    # Raise effort cap so disturbance + policy effort isn't clamped at the training limit.
    env_cfg.robot_cfg.actuators["cart_actuator"].effort_limit_sim = 10000.0
    env_cfg.scene.num_envs = args_cli.num_envs

    if args_cli.experiment_name is not None:
        agent_cfg.experiment_name = args_cli.experiment_name

    # convert deprecated policy cfg (RslRlPpoActorCriticCfg) to new actor/critic format
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    # --- checkpoint resolution -----------------------------------------------
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Loading experiment from: {log_root_path}")

    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        run_dir = args_cli.load_run if args_cli.load_run is not None else ".*"
        resume_path = get_checkpoint_path(log_root_path, run_dir, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    # --- environment ---------------------------------------------------------
    env = gym.make(TASK_NAME, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    base_env: Crane{TitleCase}Env = env.unwrapped
    base_env.push_left = False
    base_env.push_right = False
    base_env.force_on_load = False

    # --- UI panel (buttons/checkbox manage disturbance state via callbacks) --
    panel, _force_model, _target_model = _build_ui(base_env)  # noqa: F841 — keep refs alive
    print("[play_interactive] Hold Push ← / Push → to apply disturbance. Checkbox selects pedestal or load target.")

    # --- policy --------------------------------------------------------------
    print(f"[INFO] Loading checkpoint: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=base_env.device)

    # get_policy() returns the actor model; reset() is only meaningful for RNN policies
    policy_nn = runner.alg.get_policy()

    dt = env.unwrapped.step_dt

    # --- simulation loop -----------------------------------------------------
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
```

**Substitutions applied vs the single-crane reference:**
- `"Isaac-Crane-Direct-v0"` → `"{GymID}"` (TASK_NAME and argparse description)
- `CraneEnv` → `Crane{TitleCase}Env` (import, type hint, cast)
- `from isaaclab_tasks.direct.crane.crane_env import CraneEnv` → `from isaaclab_tasks.direct.crane_{name}.crane_{name}_env import Crane{TitleCase}Env`
- Docstring path → `direct/crane_{name}/play_interactive.py`
- `--experiment_name` help text references `crane_{name}_anti_sway`

Everything else (argparse, AppLauncher, UI layout, simulation loop, checkpoint logic) is identical to the reference.

---

## Verification
After generating all files, tell the user:
1. Asset viewer: `python source/isaaclab_tasks/isaaclab_tasks/direct/crane_{name}/view_crane_{name}.py --orbit`
2. Training (if RL env generated): `python scripts/reinforcement_learning/rsl_rl/train.py --task {GymID} --headless --num_envs 64`
3. Play (after training): `python source/isaaclab_tasks/isaaclab_tasks/direct/crane_{name}/play_interactive.py --num_envs 1`
