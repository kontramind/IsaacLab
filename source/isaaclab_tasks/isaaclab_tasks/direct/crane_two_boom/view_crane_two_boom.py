"""Geometry viewer for the 2-boom crane asset.

Run:
    python source/isaaclab_tasks/isaaclab_tasks/direct/crane_two_boom/view_crane_two_boom.py
    python source/isaaclab_tasks/isaaclab_tasks/direct/crane_two_boom/view_crane_two_boom.py --orbit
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

    boom_params = [
        (getattr(cfg, "boom1_length"), getattr(cfg, "boom1_elevation_deg")),
        (getattr(cfg, "boom2_length"), getattr(cfg, "boom2_elevation_deg")),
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
    boom1_length: Annotated[float, typer.Option()] = 5.0,
    boom1_elevation_deg: Annotated[float, typer.Option()] = 60.0,
    boom2_length: Annotated[float, typer.Option()] = 2.0,
    boom2_elevation_deg: Annotated[float, typer.Option()] = 0.0,
    wire_length: Annotated[float, typer.Option()] = 2.0,
    rail_length: Annotated[float, typer.Option()] = 6.0,
):
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
    from isaaclab_assets.robots.crane_two_boom_custom import CraneTwoBoomCustomCfg, spawn_crane_two_boom_custom

    cfg = CraneTwoBoomCustomCfg(
        boom1_length=boom1_length,
        boom1_elevation_deg=boom1_elevation_deg,
        boom2_length=boom2_length,
        boom2_elevation_deg=boom2_elevation_deg,
        wire_length=wire_length,
        rail_length=rail_length,
    )

    sim = SimulationContext(SimulationCfg(dt=1 / 60, render_interval=1))
    spawn_crane_two_boom_custom("/World/Crane", cfg, translation=(0.0, 0.0, 0.0))
    spawn_ground_plane("/World/ground", GroundPlaneCfg())
    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    light_cfg.func("/World/Light", light_cfg)

    _target, _radius, _height = _compute_orbit_params(cfg)
    sim.reset()

    r = orbit_radius if orbit_radius is not None else _radius
    h = orbit_height if orbit_height is not None else _height

    sim.set_camera_view(eye=(r, 0.0, h), target=_target)
    print("[view_crane_two_boom] Scene ready — close the window to exit.")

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
