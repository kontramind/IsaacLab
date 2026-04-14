# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Procedural 2-boom crane-on-rail USD articulation.

Chain: slider → pedestal → boom1 → boom2 → load
Joint names for RL:
    slider_to_pedestal  — prismatic (Y), actuated
    boom2_tip_to_load   — revolute  (X), passive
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
def spawn_crane_two_boom_custom(
    prim_path: str,
    cfg: "CraneTwoBoomCustomCfg",
    translation=None,
    orientation=None,
    **kwargs,
):
    stage = get_current_stage()

    # --- compute boom geometries ---
    boom_params = [
        (cfg.boom1_length, cfg.boom1_elevation_deg, 100.0),
        (cfg.boom2_length, cfg.boom2_elevation_deg, 75.0),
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
        stage, prim_path, "boom2_tip_to_load",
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
class CraneTwoBoomCustomCfg(SpawnerCfg):
    """Configuration for the procedural 2-boom crane spawner."""

    func: object = spawn_crane_two_boom_custom

    rail_length: float = 6.0
    cart_joint_limit: float = 5.0

    boom1_length: float = 5.0
    boom1_elevation_deg: float = 60.0
    boom2_length: float = 2.0
    boom2_elevation_deg: float = 0.0

    wire_length: float = 2.0
    load_mass: float = 100.0


CRANE_TWO_BOOM_CUSTOM_CFG = ArticulationCfg(
    spawn=CraneTwoBoomCustomCfg(),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={"slider_to_pedestal": 0.0, "boom2_tip_to_load": 0.0},
    ),
    actuators={
        "cart_actuator": ImplicitActuatorCfg(
            joint_names_expr=["slider_to_pedestal"],
            effort_limit_sim=2000.0,
            stiffness=0.0,
            damping=10.0,
        ),
        "load_actuator": ImplicitActuatorCfg(
            joint_names_expr=["boom2_tip_to_load"],
            effort_limit_sim=2000.0,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)
