#!/usr/bin/env python3
"""Generate k-Wave solver input HDF5 files for the Metal-vs-OMP validation battery.

Uses k-wave-python's save_to_disk_exit mode: the Python front end assembles the exact
input file the C++ solvers consume, then exits without simulating.

Usage: ./venv/bin/python generate_inputs.py [case ...]   (no args: all cases)
Outputs land in tests/inputs/<case>.h5
"""

import os
import sys

import numpy as np

from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder2D import kspaceFirstOrder2D
from kwave.kspaceFirstOrder3D import kspaceFirstOrder3D
from kwave.options.simulation_execution_options import SimulationExecutionOptions
from kwave.options.simulation_options import SimulationOptions
from kwave.utils.mapgen import make_ball, make_disc

INPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")

C0   = 1500.0   # m/s
RHO0 = 1000.0   # kg/m^3
DX   = 1e-4     # m
NT   = 100


def base_grid_3d(n=64):
    grid = kWaveGrid(Vector([n, n, n]), Vector([DX, DX, DX]))
    grid.makeTime(C0, cfl=0.3)
    grid.setTime(NT, grid.dt)
    return grid


def base_grid_2d(n=128):
    grid = kWaveGrid(Vector([n, n]), Vector([DX, DX]))
    grid.makeTime(C0, cfl=0.3)
    grid.setTime(NT, grid.dt)
    return grid


def ball_p0(grid, magnitude=1.0):
    source = kSource()
    n = grid.Nx
    source.p0 = magnitude * make_ball(Vector([grid.Nx, grid.Ny, grid.Nz]),
                                      Vector([n // 2, n // 2, n // 2]), 4)
    return source


def disc_p0(grid, magnitude=1.0):
    source = kSource()
    source.p0 = magnitude * make_disc(Vector([grid.Nx, grid.Ny]),
                                      Vector([grid.Nx // 2, grid.Ny // 2]), 6)
    return source


def plane_sensor_3d(grid):
    sensor = kSensor()
    mask = np.zeros((grid.Nx, grid.Ny, grid.Nz), dtype=bool)
    mask[:, :, grid.Nz // 2] = True
    sensor.mask = mask
    return sensor


def line_sensor_2d(grid):
    sensor = kSensor()
    mask = np.zeros((grid.Nx, grid.Ny), dtype=bool)
    mask[:, grid.Ny // 2] = True
    sensor.mask = mask
    return sensor


def homogeneous_medium():
    return kWaveMedium(sound_speed=C0, density=RHO0)


def layered_medium_3d(grid):
    c = C0 * np.ones((grid.Nx, grid.Ny, grid.Nz))
    rho = RHO0 * np.ones((grid.Nx, grid.Ny, grid.Nz))
    c[:, :, grid.Nz // 2:] = 1.3 * C0
    rho[:, :, grid.Nz // 2:] = 1.2 * RHO0
    return kWaveMedium(sound_speed=c, density=rho)


def case_t01():
    """3D homogeneous, linear, lossless, p0 ball source, plane sensor."""
    grid = base_grid_3d()
    return grid, homogeneous_medium(), ball_p0(grid), plane_sensor_3d(grid), True


def case_t02():
    """2D homogeneous, linear, lossless, p0 disc source, line sensor."""
    grid = base_grid_2d()
    return grid, homogeneous_medium(), disc_p0(grid), line_sensor_2d(grid), False


def case_t03():
    """3D heterogeneous c0/rho0 (layered), linear, lossless, p0 ball source."""
    grid = base_grid_3d()
    return grid, layered_medium_3d(grid), ball_p0(grid), plane_sensor_3d(grid), True


def case_t04():
    """3D homogeneous with power-law absorption, p0 ball source (fast-math canary)."""
    grid = base_grid_3d()
    medium = kWaveMedium(sound_speed=C0, density=RHO0,
                         alpha_coeff=0.75, alpha_power=1.5)
    return grid, medium, ball_p0(grid), plane_sensor_3d(grid), True


def case_t05():
    """3D nonlinear (BonA) + power-law absorption + heterogeneous rho0."""
    grid = base_grid_3d()
    rho = RHO0 * np.ones((grid.Nx, grid.Ny, grid.Nz))
    rho[:, :, grid.Nz // 2:] = 1.2 * RHO0
    medium = kWaveMedium(sound_speed=C0, density=rho,
                         alpha_coeff=0.75, alpha_power=1.5, BonA=6.0)
    source = ball_p0(grid, magnitude=1.0e5)   # drive it hard enough to be nonlinear
    return grid, medium, source, plane_sensor_3d(grid), True


def tone_burst(grid, cycles=3, freq=2e6, magnitude=1.0):
    t = np.arange(grid.Nt) * grid.dt
    burst = magnitude * np.sin(2 * np.pi * freq * t)
    window = np.exp(-((t - cycles / freq) / (cycles / freq / 2)) ** 2)
    return (burst * window).astype(np.float32)


def case_t06():
    """3D homogeneous, additive velocity source (ux) - scaled-source path."""
    grid = base_grid_3d()
    source = kSource()
    mask = np.zeros((grid.Nx, grid.Ny, grid.Nz), dtype=bool)
    mask[16, :, :] = True
    source.u_mask = mask
    source.ux = (1e-6 * tone_burst(grid))[np.newaxis, :]
    source.u_mode = "additive"
    return grid, homogeneous_medium(), source, plane_sensor_3d(grid), True


def case_t06d():
    """3D homogeneous, dirichlet velocity source (ux)."""
    grid, medium, source, sensor, is3d = case_t06()
    source.u_mode = "dirichlet"
    return grid, medium, source, sensor, is3d


def case_t07():
    """3D homogeneous with Stokes absorption (alpha_power = 2)."""
    grid = base_grid_3d()
    medium = kWaveMedium(sound_speed=C0, density=RHO0,
                         alpha_coeff=0.5, alpha_power=2.0)
    medium.alpha_mode = "stokes"
    return grid, medium, ball_p0(grid), plane_sensor_3d(grid), True


def case_t08():
    """3D homogeneous, cuboid-corners sensor mask."""
    grid = base_grid_3d()
    sensor = kSensor()
    # Two cuboids in the opposing-corners format (0-based, converted by kwave to 1-based).
    sensor.mask = np.array([[10, 10, 10, 20, 20, 20],
                            [40, 30, 24, 50, 44, 30]]).T
    return grid, homogeneous_medium(), ball_p0(grid), sensor, True


def case_t09():
    """2D nonlinear + power-law absorbing, heterogeneous sound speed."""
    grid = base_grid_2d()
    c = C0 * np.ones((grid.Nx, grid.Ny))
    c[:, grid.Ny // 2:] = 1.25 * C0
    medium = kWaveMedium(sound_speed=c, density=RHO0,
                         alpha_coeff=0.75, alpha_power=1.5, BonA=6.0)
    return grid, medium, disc_p0(grid, magnitude=1.0e5), line_sensor_2d(grid), False


def case_t11():
    """3D homogeneous, additive pressure source (tone burst)."""
    grid = base_grid_3d()
    source = kSource()
    mask = np.zeros((grid.Nx, grid.Ny, grid.Nz), dtype=bool)
    mask[16, 24:40, 24:40] = True
    source.p_mask = mask
    source.p = (1e3 * tone_burst(grid))[np.newaxis, :]
    source.p_mode = "additive"
    return grid, homogeneous_medium(), source, plane_sensor_3d(grid), True


def case_t11d():
    """3D homogeneous, dirichlet pressure source."""
    grid, medium, source, sensor, is3d = case_t11()
    source.p_mode = "dirichlet"
    return grid, medium, source, sensor, is3d


CASES = {
    "t01": case_t01,
    "t02": case_t02,
    "t03": case_t03,
    "t04": case_t04,
    "t05": case_t05,
    "t06": case_t06,
    "t06d": case_t06d,
    "t07": case_t07,
    "t08": case_t08,
    "t09": case_t09,
    "t11": case_t11,
    "t11d": case_t11d,
}


def generate(case_name):
    grid, medium, source, sensor, is_3d = CASES[case_name]()
    os.makedirs(INPUT_DIR, exist_ok=True)
    input_file = os.path.join(INPUT_DIR, f"{case_name}.h5")

    options = SimulationOptions(
        save_to_disk=True,
        input_filename=input_file,
        save_to_disk_exit=True,
        pml_inside=True,
        data_cast="single",
    )
    exec_options = SimulationExecutionOptions(is_gpu_simulation=False)

    run = kspaceFirstOrder3D if is_3d else kspaceFirstOrder2D
    run(kgrid=grid, source=source, sensor=sensor, medium=medium,
        simulation_options=options, execution_options=exec_options)

    print(f"{case_name}: wrote {input_file}")


if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    for name in names:
        generate(name)
