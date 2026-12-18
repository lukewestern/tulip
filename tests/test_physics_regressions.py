"""Physical invariants and analytic regressions for the transport corrections."""

import numpy as np
import pytest

from tulip.footprint import FootprintGrid, _record_reflected_segment
from tulip.meteorology import MetDataCache
from tulip.turbulence import (
    calculate_turbulence_at_particles,
    integrate_ornstein_uhlenbeck,
    update_ornstein_uhlenbeck,
)
from tulip.utils import advect_spherical


@pytest.fixture
def column():
    heights = np.array([12000., 9000., 6000., 4000., 2000., 1000., 50.])
    shape = (len(heights), 3, 3)
    return dict(
        x_indices=np.array([1]), y_indices=np.array([1]),
        z_particles=np.array([500.]), p_particles=np.array([95000.]),
        pblh_at_particles=np.array([1000.]),
        u_3d=np.zeros(shape), v_3d=np.zeros(shape),
        height_3d=np.broadcast_to(heights[:, None, None], shape).copy(),
        rho_vals=np.full(shape, 1.2), T_surface=np.array([290.]),
        heatflux_particles=np.array([100.]), latitude=np.array([45.]),
        ustar_at_particles=np.array([0.3]), surface_roughness_particles=np.array([0.1]),
        lev_coords=np.arange(1, len(heights) + 1),
        x_coords=np.arange(3) * 10000., y_coords=np.arange(3) * 10000.,
    )


def stats(column, **changes):
    return calculate_turbulence_at_particles(**{**column, **changes})


def test_surface_density_is_independent_of_top_density_and_level_order(column):
    expected = stats(column)
    column['rho_vals'][0] = 2.5e-5
    actual = stats(column)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b)
    for key in ('height_3d', 'rho_vals', 'u_3d', 'v_3d'):
        column[key] = column[key][::-1]
    for a, b in zip(stats(column), expected):
        np.testing.assert_allclose(a, b)


def test_weak_buoyancy_approaches_neutral_and_strong_buoyancy_is_convective(column):
    neutral = stats(column, heatflux_particles=np.array([0.]))
    for H in (-1e-4, 1e-4):
        for actual, expected in zip(stats(column, heatflux_particles=np.array([H])), neutral):
            np.testing.assert_allclose(actual, expected)
    # |L| < 1 m is strongly convective at this friction velocity.
    result = stats(column, heatflux_particles=np.array([300.]), ustar_at_particles=np.array([0.05]))
    assert result[2][0] > 0.5


@pytest.mark.parametrize('heat', [-50., 0., 100.])
@pytest.mark.parametrize('height', [17., 500., 800., 950.])
def test_returned_hanna_gradient_matches_its_variance(column, heat, height):
    delta = 1e-3
    base = dict(heatflux_particles=np.array([heat]))
    actual = stats(column, **base, z_particles=np.array([height]))
    lower = stats(column, **base, z_particles=np.array([height - delta]))
    upper = stats(column, **base, z_particles=np.array([height + delta]))
    derivative = (np.sqrt(upper[2]) - np.sqrt(lower[2])) / (2. * delta)
    np.testing.assert_allclose(actual[6], derivative, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize('height', [10., 50., 500.])
def test_unstable_timescales_match_hanna_equations(column, height):
    result = stats(column, z_particles=np.array([height]))
    L = -0.3**3 * 290. * 1.2 * 1005. / (0.4 * 9.80665 * 100.)
    wstar = (9.80665 * 1000. * 100. / (290. * 1.2 * 1005.))**(1./3.)
    eta = height / 1000.
    sigma = np.sqrt(1.2 * wstar**2 * (1. - 0.9 * eta) * eta**(2./3.)
                    + (1.8 - 1.4 * eta) * 0.3**2) + 0.01
    if height < abs(L):
        expected = 0.1 * height / (sigma * (0.55 - 0.38 * abs(height / L)))
    elif eta < 0.1:
        expected = 0.59 * height / sigma
    else:
        expected = 0.15 * 1000. / sigma * (1. - np.exp(-5. * eta))
    assert result[2][0] == pytest.approx(sigma**2)
    assert result[5][0] == pytest.approx(max(30., expected))


def test_stable_timescales_and_shallow_boundary_layer(column):
    result = stats(column, heatflux_particles=np.array([-50.]))
    eta = 0.5
    su, sw = 0.01 + 2. * 0.3 * (1. - eta), 0.01 + 1.3 * 0.3 * (1. - eta)
    tu = max(10., 0.15 * 1000. * np.sqrt(eta) / su)
    assert result[3][0] == pytest.approx(tu)
    assert result[4][0] == pytest.approx(max(10., 0.467 * 0.15 * 1000. * np.sqrt(eta) / su))
    assert result[5][0] == pytest.approx(max(30., 0.1 * 1000. / sw * eta**0.8))
    # A parcel at 75 m is above an actual 50 m stable PBL.
    result = stats(column, pblh_at_particles=np.array([50.]), z_particles=np.array([75.]))
    assert np.sqrt(result[2][0]) == pytest.approx(0.01)


@pytest.mark.parametrize('pblh', [0., -10., np.nan])
def test_missing_boundary_layer_uses_free_troposphere(column, pblh):
    result = stats(column, pblh_at_particles=np.array([pblh]))
    assert np.sqrt(result[2][0]) == pytest.approx(0.01)
    assert result[6][0] == pytest.approx(0.)


def test_free_troposphere_uses_height_and_a_consistent_signed_gradient(column):
    h = column['height_3d']
    column['u_3d'] = 50. + 10. * (h / 1000.)**2
    result = stats(column, z_particles=np.array([4500.]))
    assert result[6][0] > 0.
    below = stats(column, z_particles=np.array([4499.]))
    above = stats(column, z_particles=np.array([4501.]))
    assert result[6][0] == pytest.approx((np.sqrt(above[2][0]) - np.sqrt(below[2][0])) / 2.)
    # Layer labels and particle pressures cannot change geometric sampling.
    other = stats(column, z_particles=np.array([4500.]), p_particles=np.array([10.]), lev_coords=np.arange(7)[::-1])
    for a, b in zip(result, other):
        np.testing.assert_allclose(a, b)
    for key in ('height_3d', 'rho_vals', 'u_3d', 'v_3d'):
        column[key] = column[key][::-1]
    for a, b in zip(result, stats(column, z_particles=np.array([4500.]))):
        np.testing.assert_allclose(a, b)


def test_directional_wind_shear_generates_free_tropospheric_turbulence(column):
    angle = np.linspace(0., np.pi, 7)[:, None, None]
    column['u_3d'][:] = 15. * np.cos(angle)
    column['v_3d'][:] = 15. * np.sin(angle)
    result = stats(column, z_particles=np.array([4000.]))
    assert np.sqrt(result[2][0]) > 0.02


def test_absolute_vorticity_respects_coriolis_sign(column):
    h = column['height_3d']
    y = column['y_coords'][None, :, None]
    column['u_3d'] = 10. + h * 0.01 + y * 1e-4
    north = stats(column, z_particles=np.array([4000.]))
    south = stats(column, z_particles=np.array([4000.]), u_3d=-column['u_3d'], latitude=np.array([-45.]))
    for a, b in zip(north, south):
        np.testing.assert_allclose(a, b)


@pytest.mark.parametrize('dt', [1e-7, 1., 300.])
def test_forced_ou_velocity_and_displacement_have_exact_means(dt):
    tau, force, initial = 10., 0.02, 0.3
    w, dz = integrate_ornstein_uhlenbeck(initial, 0.25, tau, dt, 0., 0., force)
    a = np.exp(-dt / tau)
    expected_w = a * initial + force * tau * (-np.expm1(-dt / tau))
    # Long-double arithmetic gives an independent small-step reference.
    r = np.longdouble(dt) / tau
    expected_dz = tau * (-np.expm1(-r)) * initial + force * tau**2 * (r + np.expm1(-r))
    assert w == pytest.approx(expected_w)
    assert dz == pytest.approx(float(expected_dz), rel=1e-10, abs=1e-17)
    assert update_ornstein_uhlenbeck(initial, 0.25, tau, dt, 0., force) == pytest.approx(w)


@pytest.mark.parametrize('dt', [0.1, 300.])
def test_joint_ou_moments_preserve_ballistic_and_diffusive_limits(dt):
    rng = np.random.default_rng(82311)
    n, variance, tau = 200000, 0.25, 10.
    initial = rng.normal(size=n) * np.sqrt(variance)
    w, displacement = integrate_ornstein_uhlenbeck(initial, variance, tau, dt,
                                                   rng.normal(size=n), rng.normal(size=n))
    q = -np.expm1(-dt / tau)
    expected_var = 2. * variance * tau * (dt - tau * q)
    assert np.var(w) == pytest.approx(variance, rel=0.015)
    assert np.var(displacement) == pytest.approx(expected_var, rel=0.015)
    covariance = np.mean((w - w.mean()) * (displacement - displacement.mean()))
    assert covariance == pytest.approx(variance * tau * q, rel=0.06)


def test_spherical_zonal_motion_uses_the_particles_latitude():
    latitude = np.array([10., 33.5, 70.])
    lon, lat = advect_spherical(np.zeros(3), latitude, 1000., 0.)
    np.testing.assert_allclose(np.deg2rad(lon) * 6371000. * np.cos(np.deg2rad(latitude)), 1000.)
    np.testing.assert_allclose(lat, latitude)


def test_footprint_rejects_points_just_outside_all_edges():
    grid = FootprintGrid((10., 11.), (80., 81.), 0.1, 0.1)
    grid.add_particles(np.array([9.99, 10.5, 11.01, 10.5]), np.array([80.5, 79.99, 80.5, 81.01]))
    assert grid.footprint.sum() == 0.


def test_residence_splits_source_layer_and_horizontal_cells():
    grid = FootprintGrid((0., 1.), (0., 1.), 0.25, 1.)
    # Rising from 50 to 350 m: only the first 1/6 of the path is in the layer.
    exit_fraction = grid.add_segment(0.5, 0.1, 50., 0.5, 0.9, 350., 300., 100.)
    assert exit_fraction[0] == 1.
    assert grid.footprint.sum() == pytest.approx(50.)
    # Constant height crosses all four longitude cells, 50 seconds in each.
    grid.footprint[:] = 0.
    grid.add_segment(0.5, 0., 50., 0.5, 1., 50., 200., 100.)
    np.testing.assert_allclose(grid.footprint[0], [50., 50., 50., 50.])


def test_ground_reflection_and_absorbing_domain_residence():
    grid = FootprintGrid((0., 1.), (0., 1.), 0.1, 0.1)
    arr = lambda v: np.array([v], float)
    alive = np.array([True])
    _record_reflected_segment(grid, (arr(.5), arr(.5), arr(50.)),
                             (arr(.5), arr(.5), arr(-250.)), arr(300.), arr(1.), alive, 100., 15000.)
    assert grid.footprint.sum() == pytest.approx(150.)
    grid.footprint[:] = 0.
    exit_fraction = grid.add_segment(.5, .5, 50., .5, 1.5, 50., 100., 100.)
    assert exit_fraction[0] == pytest.approx(.5)
    assert grid.footprint.sum() == pytest.approx(50.)


@pytest.mark.parametrize('case', ['terrain', 'moving_isobars', 'pressure_tendency'])
def test_pressure_velocity_conversion_includes_coordinate_motion(case):
    cache = MetDataCache('', '', '', -1., 1., -1., 1.)
    lat, lon = np.array([-1., 0., 1.]), np.array([-1., 0., 1.])
    lon2, lat2 = np.meshgrid(lon, lat)
    cache.coordinate_cache = dict(lat2d=lat2, lon2d=lon2)
    x = np.deg2rad(lon2) * 6371000. * np.cos(np.deg2rad(lat2))
    levels = np.array([5000., 1000., 50.])[:, None, None]
    z = np.broadcast_to(levels, (3, 3, 3)).copy()
    p = 100000. - 1.2 * 9.81 * z
    u, v, omega = np.full_like(z, 10.), np.zeros_like(z), np.zeros_like(z)
    cache._height_tendency = np.zeros_like(z)
    cache._pressure_tendency = np.zeros_like(z)
    expected = 0.
    if case == 'terrain':
        z -= 0.01 * x
        expected = -0.1
    elif case == 'moving_isobars':
        cache._height_tendency[:] = 0.3
        expected = 0.3
    else:
        cache._pressure_tendency[:] = 4.
        expected = 4. / (1.2 * 9.81)
    fields = (u, v, omega, np.full_like(z, 290.), z, p)
    w = cache.get_vertical_velocity(np.datetime64('2020-01-01'), fields)
    np.testing.assert_allclose(w[:, 1, 1], expected, atol=1e-12)


@pytest.fixture
def deterministic_runner(monkeypatch):
    import tulip.footprint as fp
    class ConstantMet:
        east = 0.
        vertical = -1.  # forward descending = backward rising
        def __init__(self, *args):
            coords = np.array([0., .5, 1.])
            lon2, lat2 = np.meshgrid(coords, coords)
            self.coordinate_cache = dict(lat2d=lat2, lon2d=lon2)
        def get_interpolated_data(self, time):
            shape = (3, 3, 3)
            z = np.broadcast_to(np.array([5000., 1000., 0.])[:, None, None], shape)
            p = 100000. - 1.2 * 9.81 * z
            surface = np.ones((3, 3))
            return (np.full(shape, self.east), np.zeros(shape), np.zeros(shape), p / (287.05 * 1.2),
                    z, p, np.full(shape, 1.2), surface * 1000., surface * .3,
                    surface * 290., surface * 0., surface * .1)
        def get_vertical_velocity(self, time, fields):
            return np.full((3, 3, 3), self.vertical)
    def no_turbulence(*args, **kwargs):
        n = len(args[2])
        zeros, tau = np.zeros(n), np.full(n, 300.)
        return zeros, zeros, zeros, tau, tau, tau, zeros
    monkeypatch.setattr(fp, 'MetDataCache', ConstantMet)
    monkeypatch.setattr(fp, 'calculate_turbulence_at_particles', no_turbulence)
    monkeypatch.setattr(fp, 'calculate_drift_correction_hanna', lambda *args: np.zeros(len(args[0])))
    def run(**kwargs):
        params = dict(receptor_lon=.5, receptor_lat=.5, receptor_height=50.,
                      footprint_bounds=((0., 1.), (0., 1.)), start_time='2020-01-01T12:00',
                      duration_hours=300./3600., n_particles=10)
        params.update(kwargs)
        return fp.run_lpdm_footprint(**params)
    return run, ConstantMet


@pytest.mark.parametrize('dt', [10., 60., 300.])
def test_full_runner_recovers_ballistic_surface_residence(deterministic_runner, dt):
    run, _ = deterministic_runner
    grid = run(dt=dt, max_substep=300.)
    expected = 0.029 / (100. * 1.2) * 50.
    assert grid.footprint.sum() == pytest.approx(expected)


def test_full_runner_accepts_integer_domain_bounds(deterministic_runner):
    run, _ = deterministic_runner
    grid = run(footprint_bounds=((0, 1), (0, 1)), dt=300, max_substep=120,
               fp_layer_height=100, ztop=15000)
    assert grid.footprint.sum() == pytest.approx(0.029 / (100. * 1.2) * 50.)


def test_full_runner_ground_reflection_residence(deterministic_runner, monkeypatch):
    import tulip.footprint as fp
    run, met = deterministic_runner
    met.vertical = 0.
    # Ballistic turbulent velocity reflects elastically. A constant mean wind
    # into the ground would violate the mean flow's impermeability condition.
    def ballistic(*args, **kwargs):
        n = len(args[2])
        zero, one, tau = np.zeros(n), np.ones(n), np.full(n, 1e30)
        return zero, zero, one, tau, tau, tau, zero
    monkeypatch.setattr(fp, 'calculate_turbulence_at_particles', ballistic)
    monkeypatch.setattr(fp.np.random, 'normal', lambda size: -np.ones(size))
    grid = run(dt=300.)
    assert grid.footprint.sum() == pytest.approx(0.029 / (100. * 1.2) * 150.)


def test_full_runner_counts_only_time_before_domain_exit(deterministic_runner):
    run, met = deterministic_runner
    met.vertical, met.east = 0., 1000.
    grid = run(dt=300., max_substep=300.)
    time_inside = 6371000. * np.cos(np.deg2rad(.5)) * np.deg2rad(.5) / 1000.
    assert grid.footprint.sum() == pytest.approx(0.029 / (100. * 1.2) * time_inside)


def test_cell_crossings_are_symmetric_in_both_directions():
    forward = FootprintGrid((10., 11.), (80., 81.), .1, .1)
    backward = FootprintGrid((10., 11.), (80., 81.), .1, .1)
    forward.add_segment(10.1, 80.1, 50., 10.9, 80.9, 50., 1., 100.)
    backward.add_segment(10.9, 80.9, 50., 10.1, 80.1, 50., 1., 100.)
    np.testing.assert_allclose(forward.footprint, backward.footprint, atol=1e-11)
    assert forward.footprint.sum() == pytest.approx(1.)
    # Sub-ulp probing at an exact cell edge must still make progress.
    forward.add_segment(10.5, 80.5, 50., 10.8, np.nextafter(80.5, 0.), 50., 1., 100.)
    assert forward.footprint.sum() == pytest.approx(2.)


def test_independent_particle_clocks_preserve_analytic_residence(deterministic_runner, monkeypatch):
    import tulip.footprint as fp
    run, met = deterministic_runner
    met.vertical = 0.
    def ballistic(*args, **kwargs):
        n = len(args[2])
        zero, one, tau = np.zeros(n), np.ones(n), np.full(n, 1e30)
        return zero, zero, one, tau, tau, tau, zero
    calls = 0
    def initial_velocity(size):
        nonlocal calls
        calls += 1
        if calls == 3:
            return np.array([-.5] * 5 + [2.] * 5)
        return np.zeros(size)
    monkeypatch.setattr(fp, 'calculate_turbulence_at_particles', ballistic)
    monkeypatch.setattr(fp.np.random, 'normal', initial_velocity)
    grid = run(dt=300.)
    # The descending half spends 300 seconds in the layer (with a bounce),
    # while the ascending half leaves it after 25 seconds.
    expected = 0.029 / (100. * 1.2) * (300. + 25.) / 2.
    assert grid.footprint.sum() == pytest.approx(expected)


def test_final_fractional_met_interval_is_counted_once(deterministic_runner):
    run, met = deterministic_runner
    met.vertical = 0.
    grid = run(dt=300., duration_hours=312.5 / 3600., n_particles=3)
    assert grid.footprint.sum() == pytest.approx(0.029 / (100. * 1.2) * 312.5)


def test_joint_ou_supports_independent_particle_timesteps():
    durations = np.array([0., 1., 300.])
    velocity, displacement = integrate_ornstein_uhlenbeck(0.3, 0.25, 10., durations, 0., 0., .02)
    for i, dt in enumerate(durations):
        v, d = integrate_ornstein_uhlenbeck(0.3, 0.25, 10., dt, 0., 0., .02)
        assert velocity[i] == pytest.approx(v)
        assert displacement[i] == pytest.approx(d)
