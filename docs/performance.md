# Transport acceleration: 17 December 2026

The accelerated implementation ran a six-hour GEOS-FP case in **72.3 s**, versus
**160.3 s** before this change: **2.22 times faster**. Both runs used one core,
20,000 particles, the same meteorology and seed, and `max_substep=120`.
The reference already contained the earlier physics corrections. The result
does not compare against the former model that used simpler physics.

Input reads and any kernel startup are included; profiling and output-file
writing are excluded. These are individual measurements on a shared machine.
A complete 20-day job has not been timed, so this result does not establish
a return to the former 20-minute runtime.

A 72-hour integration with the same 20,000-particle GEOS-FP setup completed
in **446 s (7.4 minutes)**, with finite footprints and all particles still
inside the domain. That run used the compiled/indexed path before the last
allocation and pending-list cleanup; the final cleanup retained the same
six-hour step counts. It is a longer-run check, not a second speedup ratio,
since a matching 72-hour reference run was not timed.

## Changes

- Interpolate 3D meteorology and density only in requested native columns.
- Evaluate the native-coordinate vertical-velocity chain rule only at sampled
  grid points, using the same finite-difference stencils and precision.
- Compile vertical searches, Hanna profiles, exact OU motion, adaptive step
  selection, boundary handling and residence accumulation with optional Numba.
- Avoid repeated particle-driver copies and filter the pending particle list
  instead of scanning the whole release after every substep.
- Run the Slurm example with unbuffered output and print the active backend.

The configured 120 s transport cap, adaptive limits, particle count,
meteorology refresh and physical parameterizations are retained. Numba is
already installed in the tested `basic` environment. Other environments can
install the optional kernels with `pip install -e '.[speed]'`. Set
`TULIP_DISABLE_JIT=1` before launching Python to select the NumPy kernels.

## Reproduction

Run from the repository root, using the same interpreter for each source
version. Set `PYTHONPATH` to the source tree to compare against an earlier
checkout or saved source snapshot.

```bash
PYTHONPATH=. python -u benchmarks/benchmark_transport.py \
  --met-dir /path/to/meteorology --met geosfp \
  --start-time 2020-01-01T09:00:00 --bounds 10 70 80 180 \
  --receptor 126.3 33.5 17 --particles 20000 --hours 6 \
  --dt 300 --max-substep 120 --resolution .352 .234 \
  --seed 3147 --output /tmp/geos-six-hour.npz
```

The measured environment was Python 3.13.2, NumPy 2.2.6 and Numba 0.61.2.
[Benchmark metadata and ensemble results](../benchmarks/results/2026-12-17.json)
record the configuration, timings, step counts and footprint totals.

## Numerical checks

The complete suite passes in the job environment: **126 tests passed**.
With `TULIP_DISABLE_JIT=1`, **120 passed**, with six optional compiled checks
skipped. Checks compare the compiled OU, Hanna, adaptive motion, boundary and
residence equations with the NumPy implementations using fixed inputs. They
also compare indexed meteorology and vertical velocity with dense calculations,
including cross-midnight interpolation, native endpoints, nonuniform horizontal
coordinates, singleton axes and float32/float64 data. Both NumPy 1.26 and 2.2
were exercised, including their different scalar-promotion behavior.

Scalar math and accumulation order can alter adaptive trajectories and later
random-number assignments. The six-hour total footprint differed by **0.164%**
for the paired timing seed. Eight-seed, one-hour checks with 4,000 particles
and a regional MERRA-2 subset found a mean total-footprint change of **0.0098%**
at 17 m and **0.0000026%** at 500 m. Those changes were small relative to the
sampling variation in these cases. These checks establish numerical consistency
for the tested cases; they do not validate the LPDM against observations.
