"""Time/profile a short footprint using existing local meteorology.

Run from the repository root, with TULIP installed or PYTHONPATH=.
"""

import argparse
import cProfile
import json
import platform
import time

import numpy as np

from tulip import run_lpdm_footprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--met-dir', required=True)
    parser.add_argument('--met', choices=['merra2', 'geosfp'], default='merra2')
    parser.add_argument('--start-time', default='2020-01-01T03:00:00')
    parser.add_argument('--receptor', type=float, nargs=3, metavar=('LON', 'LAT', 'HEIGHT'),
                        default=(126.25, 33.5, 17.))
    parser.add_argument('--bounds', type=float, nargs=4,
                        metavar=('LAT_MIN', 'LAT_MAX', 'LON_MIN', 'LON_MAX'),
                        default=(33., 34., 125.625, 126.875))
    parser.add_argument('--particles', type=int, default=10000)
    parser.add_argument('--hours', type=float, default=.25)
    parser.add_argument('--mode', choices=['nearest', 'bilinear'], default='nearest')
    parser.add_argument('--max-substep', type=float, default=120.)
    parser.add_argument('--resolution', type=float, nargs=2, metavar=('LON', 'LAT'),
                        default=(.05, .05))
    parser.add_argument('--dt', type=float, default=300., help='Meteorology refresh interval in seconds')
    parser.add_argument('--seed', type=int, default=3147)
    parser.add_argument('--profile', help='Write cProfile statistics to this path')
    parser.add_argument('--output', help='Save footprint and benchmark metadata as NPZ')
    args = parser.parse_args()
    np.random.seed(args.seed)
    profiler = cProfile.Profile() if args.profile else None
    if profiler:
        profiler.enable()
    start = time.perf_counter()
    grid = run_lpdm_footprint(
        receptor_lon=args.receptor[0], receptor_lat=args.receptor[1], receptor_height=args.receptor[2],
        footprint_bounds=(tuple(args.bounds[:2]), tuple(args.bounds[2:])),
        resolution_x=args.resolution[0], resolution_y=args.resolution[1], n_particles=args.particles,
        start_time=args.start_time, duration_hours=args.hours,
        met=args.met, met_dir=args.met_dir, spatial_interp=args.mode,
        dt=args.dt, max_substep=args.max_substep)
    seconds = time.perf_counter() - start
    if profiler:
        profiler.disable()
        profiler.dump_stats(args.profile)
    metadata = dict(vars(args), seconds=seconds, total=float(grid.footprint.sum()),
                    python=platform.python_version(), numpy=np.__version__,
                    compiled=run_lpdm_footprint.__globals__.get('advance_particles') is not None,
                    source=run_lpdm_footprint.__code__.co_filename,
                    integration_steps=grid.integration_steps, particle_steps=grid.particle_steps)
    print(json.dumps(metadata))
    if args.output:
        np.savez(args.output, footprint=grid.footprint, metadata=json.dumps(metadata))


if __name__ == '__main__':
    main()
