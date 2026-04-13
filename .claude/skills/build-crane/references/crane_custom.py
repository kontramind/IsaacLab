# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Procedural crane-on-rail USD articulation.

Structure
---------
    {prim_path}/         Xform + ArticulationRootAPI (non-rigid anchor)
        root_joint       FixedJoint (world → slider)
        slider/          RigidBodyAPI (dynamic, mass=1000 kg) — fixed rail
            geometry/mesh    Cylinder, Y-axis, rail_length long
        pedestal/        RigidBodyAPI (dynamic, mass=500 kg) — base + tower only
            geometry/base_xform/    Xform at (0, 0, 0.2)
                mesh     Cube, 0.4 m side
            geometry/tower_xform/   Xform at (0, 0, 1.025)
                mesh     Cylinder, Z-axis, r=0.12, h=1.25 m
        boom_joint       FixedJoint (pedestal → boom, at tower top)
        boom/            RigidBodyAPI (dynamic, mass=100 kg) — crane boom
            geometry/mesh    Cylinder, Z-axis, r=0.08, h=boom_length (tilted at elevation_deg)
        load/            RigidBodyAPI (dynamic, mass=load_mass) — hanging pendulum
            geometry/wire_xform/    Xform at (0, 0, -wire_length/2)
                mesh     Cylinder, Z-axis, r=0.02, h=wire_length
            geometry/sphere_xform/  Xform at (0, 0, -wire_length)
                mesh     Sphere, r=0.15
        slider_to_pedestal   PrismaticJoint (Y-axis, ±cart_joint_limit)
        boom_tip_to_load     RevoluteJoint  (X-axis, passive)
                             localPos0 = boom tip in boom body frame
                             localPos1 = (0, 0, 0)  — load pivot (hanging origin)

Geometry constants
------------------
    Base block:  0.4 m cube, extends Z: 0 → 0.4 m in pedestal frame
    Tower:       r=0.12 m, h=1.25 m, extends Z: 0.4 → 1.65 m  → tower_top_z = 1.65 m
    Boom:        tilted at elevation_deg from horizontal in the XZ plane (toward +X),
                 perpendicular to the Y rail direction.
                 Boom body origin = tower top attachment point.

Boom tip (default, boom_length=4 m, elevation=60°):
    In boom body frame:  X = 4.0 * cos(60°) = 2.0 m,  Z = 4.0 * sin(60°) ≈ 3.46 m

Load:   wire hangs along −Z from origin (boom tip), sphere at (0, 0, −wire_length).
        Stable equilibrium = joint angle 0 (load hanging straight down).
        Revolute axis = X → load swings in the YZ plane (Y = along-rail sway direction).

Extensibility
-------------
To add a second boom segment, call _build_boom_body a second time with the first boom
as parent and boom1_geom.tip as attach_pos. See module-level comment in _build_boom_body.
"""

from __future__ import annotations

import dataclasses
import math

from pxr import Gf, Sdf, UsdPhysics, UsdShade

import isaaclab.sim as sim_utils
import isaaclab.sim.schemas as schemas
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
from isaaclab.sim.utils import clone, create_prim, get_current_stage
from isaaclab.utils import configclass

# ---------------------------------------------------------------------------
# Fixed geometry constants (not configurable — tied to visual proportions)
# ---------------------------------------------------------------------------

_PEDESTAL_BASE_SIZE: float = 0.4   # [m] uniform cube side length
_PEDESTAL_BASE_H: float = 0.4      # [m] cube height (= base size for a cube)
_TOWER_HEIGHT: float = 1.25        # [m] tower cylinder height
_TOWER_RADIUS: float = 0.12        # [m] tower cylinder radius
_TOWER_TOP_Z: float = _PEDESTAL_BASE_H + _TOWER_HEIGHT  # 1.65 m
_BOOM_RADIUS: float = 0.08         # [m] boom cylinder radius
_WIRE_RADIUS: float = 0.02         # [m] wire cylinder radius
_SPHERE_RADIUS: float = 0.15       # [m] load sphere radius

# ---------------------------------------------------------------------------
# Shared rigid-body / collision property configs
# ---------------------------------------------------------------------------

_RIGID_BODY_CFG = schemas.RigidBodyPropertiesCfg(
    rigid_body_enabled=True,
    kinematic_enabled=False,
    max_linear_velocity=1000.0,
    max_angular_velocity=1000.0,
    max_depenetration_velocity=100.0,
    enable_gyroscopic_forces=True,
)
_COLLISION_CFG = schemas.CollisionPropertiesCfg(collision_enabled=True)


# ---------------------------------------------------------------------------
# Boom geometry dataclass
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class _BoomGeometry:
    """Pre-computed geometry for a single boom segment.

    All coordinates are relative to the boom body's own local frame, whose
    origin sits at the attachment point (tower top or parent boom tip).
    """

    tip_x: float    # boom tip X in boom body local frame
    tip_z: float    # boom tip Z in boom body local frame
    center_x: float # boom midpoint X (cylinder Xform position in boom local frame)
    center_z: float # boom midpoint Z (cylinder Xform position in boom local frame)
    orient: tuple   # (qw, qx, qy, qz) cylinder orientation in boom local frame
    length: float   # boom cylinder height


# ---------------------------------------------------------------------------
# Internal helpers — material utilities
# ---------------------------------------------------------------------------

def _gvec3(x: float, y: float, z: float) -> Gf.Vec3f:
    """Construct a Gf.Vec3f, coercing components to float."""
    return Gf.Vec3f(float(x), float(y), float(z))


def _make_material(stage, mat_path: str, diffuse: Gf.Vec3f) -> UsdShade.Material:
    """Create a UsdPreviewSurface material at *mat_path* with *diffuse* colour."""
    material = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(diffuse)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _bind(stage, prim_path: str, material: UsdShade.Material) -> None:
    """Bind *material* to the prim at *prim_path*."""
    prim = stage.GetPrimAtPath(prim_path)
    if prim.IsValid():
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


# ---------------------------------------------------------------------------
# Build helpers — articulation structure
# ---------------------------------------------------------------------------

def _compute_boom_geometry(boom_length: float, boom_elevation_deg: float) -> _BoomGeometry:
    """Return pre-computed geometry for a boom of given length and elevation.

    The boom body's local frame origin sits at its attachment point (tower top
    or a parent boom's tip). All returned coordinates are in that frame.

    Args:
        boom_length: Length of the boom cylinder [m].
        boom_elevation_deg: Elevation of the boom above horizontal [deg].

    Returns:
        _BoomGeometry with tip, center, orientation, and length fields.
    """
    elevation_rad = math.radians(boom_elevation_deg)
    cos_e = math.cos(elevation_rad)
    sin_e = math.sin(elevation_rad)

    # Boom tip in boom body local frame (origin = attachment point)
    tip_x = cos_e * boom_length
    tip_z = sin_e * boom_length

    # Boom center (midpoint of boom cylinder along boom axis)
    center_x = cos_e * boom_length / 2.0
    center_z = sin_e * boom_length / 2.0

    # Boom cylinder orientation: rotate Z-axis toward +X by tilt_angle.
    # Rotation around Y by +tilt_angle tilts Z toward +X.
    # qw = cos(θ/2), qy = sin(θ/2), qx=qz=0
    tilt_angle_rad = math.radians(90.0 - boom_elevation_deg)
    boom_qw = math.cos(tilt_angle_rad / 2.0)
    boom_qy = math.sin(tilt_angle_rad / 2.0)
    orient = (boom_qw, 0.0, boom_qy, 0.0)

    return _BoomGeometry(
        tip_x=tip_x,
        tip_z=tip_z,
        center_x=center_x,
        center_z=center_z,
        orient=orient,
        length=boom_length,
    )


def _setup_articulation_root(
    stage, prim_path: str, translation, orientation
) -> None:
    """Create root Xform, apply ArticulationRootAPI, and set solver properties."""
    create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(prim_path))
    schemas.define_articulation_root_properties(
        prim_path,
        schemas.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
            fix_root_link=None,  # FixedJoint world→slider created manually
        ),
    )


def _build_slider(stage, prim_path: str, cfg) -> object:
    """Build the slider rail rigid body and anchor it to the world via FixedJoint.

    Args:
        stage: Active USD stage.
        prim_path: Root articulation prim path.
        cfg: CraneCustomCfg with rail_length field.

    Returns:
        Slider prim.
    """
    slider_path = f"{prim_path}/slider"
    create_prim(slider_path, "Xform")
    create_prim(
        f"{slider_path}/geometry/mesh",
        "Cylinder",
        attributes={"radius": 0.04, "height": cfg.rail_length, "axis": "Y"},
    )
    schemas.define_collision_properties(f"{slider_path}/geometry/mesh", _COLLISION_CFG)
    schemas.define_rigid_body_properties(slider_path, _RIGID_BODY_CFG)
    schemas.define_mass_properties(slider_path, schemas.MassPropertiesCfg(mass=1000.0))

    slider_prim = stage.GetPrimAtPath(slider_path)
    root_joint = UsdPhysics.FixedJoint.Define(stage, f"{prim_path}/root_joint")
    root_joint.CreateBody1Rel().SetTargets([slider_prim.GetPath()])
    return slider_prim


def _build_pedestal_tower(stage, prim_path: str, mass: float = 500.0) -> object:
    """Build the pedestal rigid body: base block + tower cylinder (no boom geometry).

    Args:
        stage: Active USD stage.
        prim_path: Root articulation prim path.
        mass: Pedestal mass [kg].

    Returns:
        Pedestal prim.
    """
    pedestal_path = f"{prim_path}/pedestal"
    create_prim(pedestal_path, "Xform")

    # Base block: 0.4 m cube, center at Z = 0.2 m in pedestal frame
    create_prim(
        f"{pedestal_path}/geometry/base_xform",
        "Xform",
        translation=(0.0, 0.0, _PEDESTAL_BASE_H / 2.0),
    )
    create_prim(
        f"{pedestal_path}/geometry/base_xform/mesh",
        "Cube",
        attributes={"size": _PEDESTAL_BASE_SIZE},
    )
    schemas.define_collision_properties(f"{pedestal_path}/geometry/base_xform/mesh", _COLLISION_CFG)

    # Tower cylinder: 1.25 m tall, center at Z = 1.025 m in pedestal frame
    tower_center_z = _PEDESTAL_BASE_H + _TOWER_HEIGHT / 2.0
    create_prim(
        f"{pedestal_path}/geometry/tower_xform",
        "Xform",
        translation=(0.0, 0.0, tower_center_z),
    )
    create_prim(
        f"{pedestal_path}/geometry/tower_xform/mesh",
        "Cylinder",
        attributes={"radius": _TOWER_RADIUS, "height": _TOWER_HEIGHT, "axis": "Z"},
    )
    schemas.define_collision_properties(f"{pedestal_path}/geometry/tower_xform/mesh", _COLLISION_CFG)

    schemas.define_rigid_body_properties(pedestal_path, _RIGID_BODY_CFG)
    schemas.define_mass_properties(pedestal_path, schemas.MassPropertiesCfg(mass=mass))

    return stage.GetPrimAtPath(pedestal_path)


def _build_boom_body(
    stage,
    prim_path: str,
    body_name: str,
    boom_geom: _BoomGeometry,
    parent_prim,
    attach_pos: tuple[float, float, float],
    mass: float = 100.0,
) -> object:
    """Build one boom segment as a separate rigid body, linked to parent via FixedJoint.

    The boom body's local frame origin sits at *attach_pos* in the parent's frame.
    Calling this function repeatedly chains arbitrarily many boom segments:

        boom2 = _build_boom_body(stage, prim_path, "boom2", boom2_geom,
                                  parent_prim=boom1_prim,
                                  attach_pos=(boom1_geom.tip_x, 0.0, boom1_geom.tip_z))

    Args:
        stage: Active USD stage.
        prim_path: Root articulation prim path.
        body_name: USD name for the body prim (e.g. ``"boom"``, ``"boom1"``).
        boom_geom: Pre-computed geometry from _compute_boom_geometry.
        parent_prim: Parent rigid-body prim (pedestal or previous boom).
        attach_pos: Attachment point in parent's local frame (x, y, z).
        mass: Boom rigid body mass [kg].

    Returns:
        Boom prim.
    """
    boom_path = f"{prim_path}/{body_name}"
    create_prim(boom_path, "Xform")

    # Boom cylinder: tilted at elevation_deg from horizontal, pointing toward +X.
    # Xform positioned at boom midpoint in boom local frame.
    create_prim(
        f"{boom_path}/geometry/mesh_xform",
        "Xform",
        translation=(boom_geom.center_x, 0.0, boom_geom.center_z),
        orientation=boom_geom.orient,
    )
    create_prim(
        f"{boom_path}/geometry/mesh_xform/mesh",
        "Cylinder",
        attributes={"radius": _BOOM_RADIUS, "height": boom_geom.length, "axis": "Z"},
    )
    schemas.define_collision_properties(f"{boom_path}/geometry/mesh_xform/mesh", _COLLISION_CFG)

    schemas.define_rigid_body_properties(boom_path, _RIGID_BODY_CFG)
    schemas.define_mass_properties(boom_path, schemas.MassPropertiesCfg(mass=mass))

    # FixedJoint: parent at attach_pos → this boom body at (0,0,0)
    boom_prim = stage.GetPrimAtPath(boom_path)
    fixed_joint = UsdPhysics.FixedJoint.Define(stage, f"{prim_path}/{body_name}_joint")
    fixed_joint.CreateBody0Rel().SetTargets([parent_prim.GetPath()])
    fixed_joint.CreateBody1Rel().SetTargets([boom_prim.GetPath()])
    fixed_joint.CreateLocalPos0Attr().Set(_gvec3(*attach_pos))
    fixed_joint.CreateLocalPos1Attr().Set(_gvec3(0.0, 0.0, 0.0))

    return boom_prim


def _build_load(
    stage,
    prim_path: str,
    wire_length: float,
    load_mass: float,
    name: str = "load",
) -> object:
    """Build the hanging load: wire cylinder + sphere rigid body.

    Args:
        stage: Active USD stage.
        prim_path: Root articulation prim path.
        wire_length: Length of the wire [m].
        load_mass: Mass of the load [kg].
        name: USD name for the load prim.

    Returns:
        Load prim.
    """
    load_path = f"{prim_path}/{name}"
    create_prim(load_path, "Xform")

    # Wire cylinder: centre at (0, 0, −wire_length/2) in load frame
    wire_center_z = -wire_length / 2.0
    create_prim(
        f"{load_path}/geometry/wire_xform",
        "Xform",
        translation=(0.0, 0.0, wire_center_z),
    )
    create_prim(
        f"{load_path}/geometry/wire_xform/mesh",
        "Cylinder",
        attributes={"radius": _WIRE_RADIUS, "height": wire_length, "axis": "Z"},
    )
    schemas.define_collision_properties(f"{load_path}/geometry/wire_xform/mesh", _COLLISION_CFG)

    # Load sphere: centred at (0, 0, −wire_length) in load frame
    create_prim(
        f"{load_path}/geometry/sphere_xform",
        "Xform",
        translation=(0.0, 0.0, -wire_length),
    )
    create_prim(
        f"{load_path}/geometry/sphere_xform/mesh",
        "Sphere",
        attributes={"radius": _SPHERE_RADIUS},
    )
    schemas.define_collision_properties(f"{load_path}/geometry/sphere_xform/mesh", _COLLISION_CFG)

    schemas.define_rigid_body_properties(load_path, _RIGID_BODY_CFG)
    schemas.define_mass_properties(load_path, schemas.MassPropertiesCfg(mass=load_mass))

    return stage.GetPrimAtPath(load_path)


def _build_joint(
    stage,
    prim_path: str,
    joint_name: str,
    body0,
    body1,
    joint_cls,
    axis: str,
    local_pos0: tuple | None = None,
    lower_limit: float | None = None,
    upper_limit: float | None = None,
):
    """Unified joint builder. Returns the joint schema object.

    Args:
        stage: Active USD stage.
        prim_path: Root articulation prim path.
        joint_name: Joint USD name.
        body0: First rigid-body prim (parent).
        body1: Second rigid-body prim (child).
        joint_cls: UsdPhysics joint class (e.g. UsdPhysics.PrismaticJoint).
        axis: Joint axis string (``"X"``, ``"Y"``, or ``"Z"``).
        local_pos0: Optional offset of joint anchor in body0 frame (x, y, z).
        lower_limit: Optional lower joint limit.
        upper_limit: Optional upper joint limit.
    """
    j = joint_cls.Define(stage, f"{prim_path}/{joint_name}")
    j.CreateAxisAttr(axis)
    j.CreateBody0Rel().SetTargets([body0.GetPath()])
    j.CreateBody1Rel().SetTargets([body1.GetPath()])
    if local_pos0 is not None:
        j.CreateLocalPos0Attr().Set(_gvec3(*local_pos0))
        j.CreateLocalPos1Attr().Set(_gvec3(0.0, 0.0, 0.0))
    if lower_limit is not None:
        j.CreateLowerLimitAttr(lower_limit)
        j.CreateUpperLimitAttr(upper_limit)
    return j


def _build_slider_joint(stage, prim_path: str, slider_prim, pedestal_prim, cart_joint_limit: float) -> None:
    """Build the prismatic slider_to_pedestal joint (Y-axis, ±cart_joint_limit)."""
    _build_joint(
        stage, prim_path, "slider_to_pedestal", slider_prim, pedestal_prim,
        UsdPhysics.PrismaticJoint, "Y",
        lower_limit=-cart_joint_limit, upper_limit=cart_joint_limit,
    )


def _build_load_joint(
    stage,
    prim_path: str,
    joint_name: str,
    parent_prim,
    load_prim,
    tip_pos: tuple[float, float, float],
) -> None:
    """Build the revolute boom_tip_to_load joint (X-axis, passive)."""
    _build_joint(
        stage, prim_path, joint_name, parent_prim, load_prim,
        UsdPhysics.RevoluteJoint, "X", local_pos0=tip_pos,
    )


def _apply_materials(
    stage,
    prim_path: str,
    slider_path: str,
    pedestal_path: str,
    boom_paths: list[str],
    load_paths: list[str],
) -> None:
    """Create UsdPreviewSurface materials and bind them to all geometry meshes.

    Args:
        stage: Active USD stage.
        prim_path: Root articulation prim path (materials stored under Looks/).
        slider_path: Slider body prim path.
        pedestal_path: Pedestal body prim path.
        boom_paths: List of boom body prim paths (one per boom segment).
        load_paths: List of load body prim paths (one per load).
    """
    looks = f"{prim_path}/Looks"
    slider_mat = _make_material(stage, f"{looks}/slider_mat", Gf.Vec3f(0.60, 0.60, 0.60))  # gray
    base_mat   = _make_material(stage, f"{looks}/base_mat",   Gf.Vec3f(0.20, 0.40, 0.80))  # blue
    wire_mat   = _make_material(stage, f"{looks}/wire_mat",   Gf.Vec3f(0.30, 0.30, 0.30))  # dark gray
    sphere_mat = _make_material(stage, f"{looks}/sphere_mat", Gf.Vec3f(0.80, 0.20, 0.20))  # red

    _bind(stage, f"{slider_path}/geometry/mesh",                slider_mat)
    _bind(stage, f"{pedestal_path}/geometry/base_xform/mesh",   base_mat)
    _bind(stage, f"{pedestal_path}/geometry/tower_xform/mesh",  base_mat)

    for i, boom_path in enumerate(boom_paths):
        mat = _make_material(stage, f"{looks}/boom{i + 1}_mat", Gf.Vec3f(0.90, 0.50, 0.10))
        _bind(stage, f"{boom_path}/geometry/mesh_xform/mesh", mat)

    for load_path in load_paths:
        _bind(stage, f"{load_path}/geometry/wire_xform/mesh",   wire_mat)
        _bind(stage, f"{load_path}/geometry/sphere_xform/mesh", sphere_mat)


# ---------------------------------------------------------------------------
# Spawner
# ---------------------------------------------------------------------------

@clone
def spawn_crane_custom(
    prim_path: str,
    cfg: CraneCustomCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Procedurally build the custom crane USD articulation.

    Args:
        prim_path: Target prim path (regex handled by @clone).
        cfg: Spawner configuration with configurable dimensions.
        translation: Root translation.
        orientation: Root orientation quaternion (w, x, y, z).

    Returns:
        The spawned root prim.
    """
    stage = get_current_stage()

    boom_geom = _compute_boom_geometry(cfg.boom_length, cfg.boom_elevation_deg)

    _setup_articulation_root(stage, prim_path, translation, orientation)
    slider_prim   = _build_slider(stage, prim_path, cfg)
    pedestal_prim = _build_pedestal_tower(stage, prim_path)
    boom_prim     = _build_boom_body(
        stage, prim_path, "boom", boom_geom,
        parent_prim=pedestal_prim,
        attach_pos=(0.0, 0.0, _TOWER_TOP_Z),
    )
    load_prim = _build_load(stage, prim_path, cfg.wire_length, cfg.load_mass)

    _build_slider_joint(stage, prim_path, slider_prim, pedestal_prim, cfg.cart_joint_limit)
    _build_load_joint(
        stage, prim_path, "boom_tip_to_load",
        boom_prim, load_prim,
        tip_pos=(boom_geom.tip_x, 0.0, boom_geom.tip_z),
    )

    _apply_materials(
        stage, prim_path,
        f"{prim_path}/slider",
        f"{prim_path}/pedestal",
        [f"{prim_path}/boom"],
        [f"{prim_path}/load"],
    )

    return stage.GetPrimAtPath(prim_path)


# ---------------------------------------------------------------------------
# Spawner config
# ---------------------------------------------------------------------------

@configclass
class CraneCustomCfg(SpawnerCfg):
    """Configuration for the procedural crane-on-rail spawner."""

    func: object = spawn_crane_custom

    rail_length: float = 4.0          # [m] slider cylinder height (visual rail)
    cart_joint_limit: float = 3.0     # [m] prismatic joint travel ±limit
    boom_length: float = 4.0          # [m] crane boom length
    boom_elevation_deg: float = 60.0  # [deg] boom elevation from horizontal
    wire_length: float = 2.0          # [m] pendulum wire length
    load_mass: float = 50.0           # [kg] hanging load mass


# ---------------------------------------------------------------------------
# ArticulationCfg
# ---------------------------------------------------------------------------

CRANE_CUSTOM_CFG = ArticulationCfg(
    spawn=CraneCustomCfg(),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={"slider_to_pedestal": 0.0, "boom_tip_to_load": 0.0},
    ),
    actuators={
        "cart_actuator": ImplicitActuatorCfg(
            joint_names_expr=["slider_to_pedestal"],
            effort_limit_sim=2000.0,
            stiffness=0.0,
            damping=10.0,
        ),
        "load_actuator": ImplicitActuatorCfg(
            joint_names_expr=["boom_tip_to_load"],
            effort_limit_sim=2000.0,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)
"""ArticulationCfg for a programmatic crane on a rail.

Slider:   Y-axis rail, 4 m long (mass=1000 kg, world-fixed)
Pedestal: base block (0.4 m) + tower (1.25 m), mass=500 kg
          Boom is a separate body (mass=100 kg) attached via FixedJoint at tower top.
Boom:     tilted at elevation_deg from horizontal in XZ plane (toward +X), mass=100 kg
          Boom tip at (2.0, 0.0, 3.46) in boom body frame (default dims).
Load:     wire (2 m) + sphere (r=0.15 m), mass=50 kg, hangs from boom tip

Joint names:
    slider_to_pedestal — prismatic (Y), actuated  (RL: action → force)
    boom_tip_to_load   — revolute  (X), passive   (RL: sway = joint angle, swings in YZ plane)
"""
