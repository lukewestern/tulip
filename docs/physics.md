# Transport physics and validation

TULIP transports inert gas particles backward from a point receptor. Heights,
PBL height and the model top are metres above local ground. Surface emissions
are molar flux densities, in mol m⁻² s⁻¹. Particles leaving the horizontal
domain or model top are absorbed; the footprint denominator remains the
original release count.

## Turbulence statistics

Surface air density comes from the lowest geometric level in each column.
The `lev` coordinate in native MERRA-2 and GEOS-FP files contains model-layer
numbers. It is never converted to pressure or compared with particle pressure.
The local `PL` and height fields determine pressure and particle position.

The Obukhov length uses upward-positive sensible heat flux, dry air density,
surface temperature and friction velocity. Neutral conditions use
`h/abs(L) < 1`; the sign of `L` distinguishes the other stability classes.
Non-positive or unavailable PBL heights select free-tropospheric statistics.
There is no imposed 200 m minimum PBL height.

The Gaussian Hanna variance and timescale equations follow the equations in
[FLEXPART's hanna implementation](https://github.com/flexpart/flexpart/blob/master/src/hanna.f90).
This includes its empirical neutral coefficients, 0.01 m/s additive background,
10 s horizontal minimum timescales and 30 s vertical minimum timescale.
The unstable near-surface and mixed-layer branches and stable timescales use
the reference equations. The returned gradient differentiates the actual
sigma profile, including the background. The profile is extended constantly
below 0.01 m AGL to regularize its surface singularity, with zero derivative
in that extension. There is no separate upper-PBL or free-tropospheric
0.3 m/s floor. Horizontal statistics describe along-/cross-wind components;
velocities and displacements are rotated into geographic east/north.

Free-tropospheric dissipation uses the deformation/absolute-vorticity and
vertical-shear formulation described by [Mirza et al.](https://doi.org/10.1002/qj.4681),
with the existing 500 m normalization depth and 100 s vertical timescale.
Vertical shear includes changes of wind direction. Coriolis retains its
hemisphere-dependent sign, and geographic derivatives use local latitude.
Dissipation is bounded to 10⁻⁶–1 m² s⁻³. Sigma is interpolated linearly in
geometric height, with a matching signed derivative and constant extension
beyond the available levels. These bounds and fixed FT horizontal statistics
remain empirical modelling choices.

## Integration and boundaries

For frozen local variance S and timescale τ, the model integrates both velocity
and its time integral using their joint Gaussian distribution. Their shared
noise preserves the correct covariance. A frozen acceleration b contributes
`b τ (1-exp(-Δt/τ))` to velocity, and
`b τ [Δt-τ(1-exp(-Δt/τ))]` to displacement. This preserves ballistic dispersion
at short times and the diffusivity `S τ` at long times.

The vertical drift acceleration is the stationary one-dimensional Gaussian
Thomson correction:

`b = (1 + w²/S) σ dσ/dz + S (dρ/dz)/ρ`.

Initial turbulent velocities use the receptor's local statistics. Each
particle has its own adaptive clock within a meteorology interval. Steps
resolve local sigma gradients, drift acceleration, source/PBL depth, and
velocity memory near boundaries. `max_substep` is an additional upper limit,
120 s by default; `dt` controls meteorology refresh, 300 s by default. Met fields
are frozen at the interval midpoint. Decrease both controls in convergence
checks.

The cap is a numerical control, not an established accuracy threshold.
The joint OU update is exact for constant coefficients even at larger steps.
Raising `max_substep` retains the local gradient, drift, layer-depth and
near-boundary limits. It can accelerate weakly turbulent transport aloft,
while having little effect where those local limits already require short
steps. Larger caps still need convergence checks because spatially varying
mean flow and turbulence, split advection and boundary paths are approximate.

The Gaussian flux mapping is applied to the integrated turbulent path when
it crosses a fixed local PBL interface. At a transmission, the endpoint
velocity innovation is rescaled to the outgoing sigma; at a reflection its
sign is reversed. Boundary steps are limited to 0.1 of the local vertical
timescale. This is a finite-step approximation to the stochastic crossing,
which must converge as the transport step decreases. Mean vertical advection
is split from that interface operation. Ground reflection is elastic.

Horizontal motion uses `dlat = dy/R` and midpoint-latitude spherical metrics
for longitude. Domains must exclude the poles and use increasing unwrapped
longitude bounds. Longitude edges are absorbing, including for global-width
domains; periodic dateline transport is not implemented.

Mean vertical velocity follows the chain rule on the native hybrid levels:

`Dz/Dt = z_t + u z_x + v z_y + z_p (omega - p_t - u p_x - v p_y)`.

Here all right-hand derivatives other than `z_p` hold the model-layer label
fixed, and z is AGL. Temporal derivatives use the same source times as the
meteorological interpolation, with one-sided secants at exact endpoints.
Below the lowest meteorological level, mean AGL vertical velocity approaches
zero linearly at the ground. The conversion includes moving pressure surfaces
and terrain and does not clip mean vertical velocities.

Footprint contributions use the fraction of each numerical path segment
inside the source layer and each horizontal cell. Segments stop at their
first domain/top exit and split at ground reflections and PBL interactions.
The weight rate is `Mair/(h_source ρ N_release)`. Density is frozen locally
over each adaptive substep. No cell-area division is needed when multiplying
these footprints by an emission flux density.

## Performance

Measured results and validation details are in the [acceleration report](performance.md).

Transport substeps are usually shorter than the meteorology refresh interval.
The default 300 s refresh therefore does not imply a 300 s transport step.
The performance changes retain the adaptive timestep rules and the configured
maximum step. Vertical brackets and weights are shared between fields;
native levels use binary searches instead of copying entire vertical profiles.
Three-dimensional temporal interpolation and density are evaluated only for
requested columns. Mean vertical velocity uses the same native-level chain
rule and finite-difference stencils, cached at requested grid points rather
than evaluated over the entire domain. FT sigma columns are also calculated
lazily. These caches are discarded when meteorology refreshes.

Install the optional compiled kernels with `pip install -e '.[speed]'`.
Numba then accelerates vertical searches, Hanna profiles, exact OU updates,
adaptive motion, boundary handling and path residence on one core. It does
not use fast-math or parallel execution; the NumPy random number generator
still supplies the transport noises. Numba compiles and caches kernels on
first use, so a first run includes compilation overhead. Without Numba the
NumPy implementation remains available. Set `TULIP_DISABLE_JIT=1` before
starting Python to use that reference implementation explicitly. Indexed
meteorology is used in both modes.

The compiled and reference equations agree to floating-point precision in
fixed-input checks. Scalar math and changes in summation order can still
change adaptive trajectories and subsequent random-number assignments;
footprints need not be bit-for-bit identical for a common random seed.

The active-particle list is filtered from the still-pending particles, rather
than scanning the whole release at every short substep. Particle selections
also use views where possible to avoid repeatedly copying the same drivers.
The monthly Slurm example runs Python unbuffered, so progress and the chosen
transport backend appear in job logs as they are printed.

The meteorology cache retains at most three daily datasets by default,
including adjacent days for temporal interpolation. Its memory use no longer
grows with the full backward duration. Direct users of `MetDataCache` can set
`max_cached_days` to a larger integer, or `None` for an unlimited cache.

For a reproducible short benchmark using existing local meteorology, run:

```bash
PYTHONPATH=. python benchmarks/benchmark_transport.py --met-dir /path/to/met --mode bilinear --profile transport.prof --output footprint.npz
python -m pstats transport.prof
```

The default case releases 10,000 particles at 33.5 N, 126.25 E, 17 m AGL at
2020-01-01 03:00 UTC and integrates backward for 15 minutes. See `--help` to
change the receptor, bounds, date, duration, and meteorology source. Compare
the same case, random seed, and environment when evaluating optimizations.
The `--max-substep` and `--dt` options vary the transport cap and meteorology
refresh independently. Compare caps of 30, 120 and 300 s across repeated
random seeds; a common seed alone does not separate numerical bias from
sampling variability when the timestep changes.
Short, small-domain timings do not establish performance for multi-day,
large-domain applications.

## Validation and limits

Run `python -m pytest -q`. Regression checks include OU covariance and
displacement variance at short and long timesteps, forced-OU means, Hanna
equations and variance derivatives, native layer labels, signed FT gradients
and Coriolis, spherical displacements, moving pressure surfaces and terrain,
ground and domain boundaries, and deterministic surface-layer residence.
Existing tests also check stationary density-weighted Gaussian mixing and
PBL flux mapping. These are analytic and idealized checks, not a validation
against atmospheric observations or a reference LPDM.

Important physical limitations remain:

- The model has Gaussian turbulent vertical velocities and no parameterized
  subgrid deep convection, convective skewness, or moist buoyancy production.
- The drift is a local stationary 1D treatment, not a complete 3D well-mixed
  model for evolving, horizontally inhomogeneous turbulence.
- The PBL interface is fixed locally during a substep. Its motion and
  unresolved entrainment are not separately parameterized.
- Mean-flow interpolation, operator splitting, finite path segments, local
  density weighting and coarse meteorological resolution introduce errors
  that require resolution/convergence checks. Nearest-neighbour sampling is
  discontinuous; bilinear mode is preferable for quantitative applications.
- There is no chemistry, deposition, or independently modelled boundary
  concentration contribution. These footprints represent inert surface-flux
  sensitivity accumulated before domain exit.

Long integrations, especially transport involving deep convection, require
application-specific comparison against observations or an established LPDM.
