"""Check physical sampling and cache lifetime after transport optimizations."""

import re

import numpy as np
import pytest
import xarray as xr

from tulip.meteorology import MetDataCache
from tulip.turbulence import calculate_turbulence_at_particles
from tulip.utils import interpolate_vertical_log_linear, nearest_vertical_indices


@pytest.mark.parametrize('nlev', [1, 2, 7, 72])
@pytest.mark.parametrize('nparticles', [17, 513])
@pytest.mark.parametrize('reverse', [False, True])
def test_vertical_sampling_preserves_log_profiles_and_nearest_levels(nlev, nparticles, reverse):
    rng = np.random.default_rng(901)
    base = np.geomspace(2., 20000., nlev)
    height = base[:, None, None] * np.array([[1., 1.1], [.9, 1.2]])
    # Include columns in both vertical orders in the same batch.
    height[:, 0, 0] = height[::-1, 0, 0].copy()
    if reverse:
        height = height[::-1]
    field = 3. + 2. * np.log(height)
    xi, yi = rng.integers(0, 2, (2, nparticles))
    z = np.geomspace(.1, 50000., nparticles)
    # Exercise exact level hits and halfway ties as well as extrapolation.
    z[0] = height[0, yi[0], xi[0]]
    z[1] = .5 * (height[0, yi[1], xi[1]] + height[-1, yi[1], xi[1]])
    expected_nearest = np.argmin(np.abs(height[:, yi, xi] - z), axis=0)
    np.testing.assert_array_equal(nearest_vertical_indices(height, z, xi, yi), expected_nearest)

    actual, _ = interpolate_vertical_log_linear(field, height, z, xi, yi)
    if nlev == 1:
        expected = field[0, yi, xi]
    else:
        ordered = np.sort(height[:, yi, xi], axis=0)
        bottom, second = np.log(ordered[:2])
        effective_log_z = np.clip(np.log(np.maximum(z, 1.)),
                                  bottom - 2. * (second - bottom), np.log(ordered[-1]))
        expected = 3. + 2. * effective_log_z
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


def test_ft_column_cache_matches_uncached_sampling_and_refresh(monkeypatch):
    import tulip.turbulence as turbulence

    levels = np.geomspace(50., 15000., 72)[::-1]
    height = np.broadcast_to(levels[:, None, None], (72, 3, 4)).copy()
    yy, xx = np.mgrid[:3, :4]
    u = 10. + height * .005 + yy * 2.
    v = 3. + height * .002 + xx * 3.
    rng = np.random.default_rng(357)
    xi, yi = rng.integers(0, 4, 513), rng.integers(0, 3, 513)
    common = dict(
        x_indices=xi, y_indices=yi, p_particles=np.full(513, 70000.),
        pblh_at_particles=np.full(513, 1000.), u_3d=u, v_3d=v,
        height_3d=height, rho_vals=np.ones_like(height), T_surface=np.full(513, 290.),
        heatflux_particles=np.zeros(513), latitude=np.full(513, 34.),
        ustar_at_particles=np.full(513, .3), surface_roughness_particles=np.full(513, .1),
        lat_coords=np.arange(33., 36.), lon_coords=np.arange(125., 129.))
    original = turbulence._free_tropospheric_sigma_columns
    counts = []

    def count_columns(*args):
        counts.append(len(args[3]))
        return original(*args)

    monkeypatch.setattr(turbulence, '_free_tropospheric_sigma_columns', count_columns)
    cache = {}
    for stage, (low, high) in enumerate([(1500., 4000.), (4000., 10000.), (2000., 8000.)]):
        common['x_indices'] = xi % 2 if stage == 0 else xi
        z = rng.uniform(low, high, 513)
        expected = calculate_turbulence_at_particles(**common, z_particles=z)
        count = len(counts)
        actual = calculate_turbulence_at_particles(**common, z_particles=z, column_cache=cache)
        assert len(counts) - count == (1 if stage < 2 else 0)
        if stage < 2:
            assert counts[-1] == 6  # Only newly occupied columns are computed.
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
    # A new meteorology interval must sample the changed shear with a fresh cache.
    common['u_3d'] = u * 2.
    refreshed = calculate_turbulence_at_particles(**common, z_particles=z, column_cache={})
    assert not np.allclose(actual[2], refreshed[2])


def test_bounded_met_cache_preserves_cross_midnight_interpolation(monkeypatch):
    import tulip.meteorology as meteorology

    def open_day(path):
        date = re.search(r'(\d{8})', path).group(1)
        day = np.datetime64(f'{date[:4]}-{date[4:6]}-{date[6:]}', 'ns')
        times = day + np.array([0, 21], dtype='timedelta64[h]')
        day_index = int((day - np.datetime64('2020-01-01')) / np.timedelta64(1, 'D'))
        coords = dict(time=times, lat=[0., 1.], lon=[0., 1.])
        surface = np.ones((2, 2, 2))
        if 'Nv' in path:
            values = dict(U=10. + day_index, V=0., OMEGA=0., T=290., H=1000., PL=90000.)
            ds = xr.Dataset({name: (('time', 'lev', 'lat', 'lon'), np.full((2, 1, 2, 2), v))
                             for name, v in values.items()}, coords={**coords, 'lev': [1]})
            for name, value in dict(PS=100000., PHIS=0.).items():
                ds[name] = (('time', 'lat', 'lon'), surface * value)
            return ds
        return xr.Dataset({name: (('time', 'lat', 'lon'), surface * value)
                           for name, value in dict(PBLH=1000., USTAR=.3, HFLUX=0., Z0M=.1, TLML=290.).items()},
                          coords=coords)

    monkeypatch.setattr(meteorology, 'open_met_file', open_day)
    bounded = MetDataCache('', 'inst3_Nv.', 'flx.', 0., 1., 0., 1.)
    unlimited = MetDataCache('', 'inst3_Nv.', 'flx.', 0., 1., 0., 1., max_cached_days=None)
    times = np.arange(np.datetime64('2020-01-02T00'), np.datetime64('2020-01-08T00'),
                      np.timedelta64(2, 'h'))[::-1]
    for time in times:
        actual, expected = bounded.get_interpolated_data(time), unlimited.get_interpolated_data(time)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
        assert len(bounded.data_cache) <= 3
    assert len(unlimited.data_cache) > 3
    assert '20200107' not in bounded.data_cache


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('coords', [([12.], [81.]), ([12., 14.], [85., 82.]),
                                   ([12., 14., 19., 24.], [81., 82., 86.])])
def test_point_vertical_velocity_matches_dense_chain_rule(dtype, coords):
    from tulip._met_fields import IndexedField, PointVerticalVelocity

    rng = np.random.default_rng(714)
    lat, lon = (np.array(c, dtype=dtype) for c in coords)
    shape = (7, len(lat), len(lon))
    height = (np.geomspace(40., 12000., 7)[:, None, None]
              + rng.uniform(-10., 10., shape)).astype(dtype)
    pressure = (1e5 * np.exp(-height / 8000.)).astype(dtype)
    fields = [rng.normal(size=shape).astype(dtype) for _ in range(4)] + [height, pressure]
    zt, pt = rng.normal(size=(2, *shape)).astype(dtype)
    cache = MetDataCache('', '', '', -1., 1., -1., 1.)
    lon2, lat2 = np.meshgrid(lon, lat)
    cache.coordinate_cache = dict(lat2d=lat2, lon2d=lon2)
    cache._height_tendency, cache._pressure_tendency = zt, pt
    expected = cache.get_vertical_velocity(None, fields)
    lazy = [IndexedField(a.shape, lambda ix, a=a: a[ix], dtype=a.dtype,
                         cache_columns=True) for a in fields]
    actual = PointVerticalVelocity(lazy, zt, pt, lat, lon)
    indices = np.indices(shape).reshape(3, -1)
    for order in (rng.permutation(indices.shape[1]), np.arange(indices.shape[1])):
        key = tuple(indices[:, order])
        np.testing.assert_allclose(actual[key], expected[key], rtol=2e-13, atol=2e-13)
    assert np.all(actual.valid)


def test_indexed_field_only_evaluates_missing_columns():
    from tulip._met_fields import IndexedField

    values = np.arange(60., dtype=np.float32).reshape(5, 3, 4)
    requested = []
    def get(key):
        requested.append(key)
        return values[key]
    field = IndexedField(values.shape, get, cache_columns=True)
    key = (np.array([0, 2, 4]), np.array([1, 1, 1]), np.array([2, 2, 2]))
    np.testing.assert_array_equal(field[key], values[key])
    assert len(requested) == 1 and len(requested[0][1]) == 1
    np.testing.assert_array_equal(field[3, 1, 2], values[3, 1, 2])
    assert len(requested) == 1
    np.testing.assert_array_equal(field[:, [1, 2], [2, 3]], values[:, [1, 2], [2, 3]])
    assert len(requested) == 2 and len(requested[1][1]) == 1
    np.testing.assert_array_equal(np.asarray(field), values)


@pytest.mark.parametrize('time', ['2020-01-02T00:00', '2020-01-02T01:00',
                                   '2020-01-02T06:00', '2020-01-02T23:00'])
def test_indexed_temporal_fields_match_dense_at_midnight_and_endpoints(time):
    # Build the cache at the native NumPy precision, without requiring met files.
    rng = np.random.default_rng(236)
    days = {}
    for day in ('20200101', '20200102', '20200103'):
        date = np.datetime64(f'{day[:4]}-{day[4:6]}-{day[6:]}', 'ns')
        times = (date + np.array([3, 6, 21], dtype='timedelta64[h]')).astype(np.int64)
        values = dict(times_3d_ns=times, times_2d_ns=times, n_times_3d=3, n_times_2d=3)
        for name, base, scale in [('u', 10., 1.), ('v', 5., 1.), ('omega', 0., .1),
                                  ('T', 285., 5.), ('H', 1000., 100.), ('PL', 90000., 1000.)]:
            values[name + '_data'] = (base + scale * rng.normal(size=(3, 4, 3, 3))).astype('f4')
        values['phis_data'] = rng.uniform(0., 10., (3, 3, 3)).astype('f4')
        for name in ('pblh', 'ustar', 'Ts', 'heatflux', 'sourfaceroughness'):
            values[name + '_data'] = rng.uniform(.1, 100., (3, 3, 3)).astype('f4')
        days[day] = values
    cache = MetDataCache('', '', '', -1., 1., -1., 1.)
    cache._load_data_for_date = days.__getitem__
    lon2, lat2 = np.meshgrid([80., 81., 82.], [30., 31., 32.])
    cache.coordinate_cache = dict(lat2d=lat2, lon2d=lon2)
    expected = cache.get_interpolated_data(time)
    zt, pt = cache._height_tendency.copy(), cache._pressure_tendency.copy()
    expected_w = cache.get_vertical_velocity(None, expected)
    actual = cache.get_particle_data(time)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(np.asarray(a), b)
    np.testing.assert_array_equal(cache._height_tendency, zt)
    np.testing.assert_array_equal(np.asarray(cache._pressure_tendency), pt)
    assert cache._pressure_tendency.dtype == pt.dtype
    w = cache.get_vertical_velocity_sampler(time, actual)
    key = tuple(np.indices(expected[0].shape).reshape(3, -1))
    np.testing.assert_allclose(w[key], expected_w[key], rtol=2e-13, atol=2e-13)


def test_compiled_kernels_match_numpy_with_fixed_inputs(monkeypatch):
    import tulip._accelerated as accelerated
    import tulip.turbulence as turbulence
    import tulip.footprint as footprint

    if accelerated.integrate_ou is None:
        pytest.skip('Numba is optional')
    rng = np.random.default_rng(321)
    n = 500
    inputs = (rng.normal(size=n), rng.uniform(.01, 4., n), rng.uniform(10., 1000., n),
              np.geomspace(1e-8, 300., n), rng.normal(size=n), rng.normal(size=n),
              rng.normal(size=n))
    actual = turbulence.integrate_ornstein_uhlenbeck(*inputs)
    monkeypatch.setattr(turbulence, 'integrate_ou', None)
    expected = turbulence.integrate_ornstein_uhlenbeck(*inputs)
    for a, b in zip(actual, expected):
        # Scalar libm and NumPy differ slightly in the cancellation-prone
        # displacement variance near the small-step series transition.
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=5e-11)
    # Random paths include descending/ascending layer crossings and domain exits.
    args = (rng.uniform(10., 11., n), rng.uniform(80., 81., n), rng.uniform(0., 300., n),
            rng.uniform(9.5, 11.5, n), rng.uniform(79.5, 81.5, n), rng.uniform(0., 300., n),
            rng.uniform(0., 10., n), 100., 15000.)
    a = footprint.FootprintGrid((10., 11.), (80., 81.), .1, .1)
    b = footprint.FootprintGrid((10., 11.), (80., 81.), .1, .1)
    exits = a.add_segment(*args)
    monkeypatch.setattr(footprint, 'accumulate_segments', None)
    np.testing.assert_allclose(exits, b.add_segment(*args), rtol=0., atol=1e-14)
    np.testing.assert_allclose(a.footprint, b.footprint, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('heat', [-100., 0., 100.])
def test_compiled_hanna_matches_numpy_in_all_layers(monkeypatch, heat):
    import tulip.turbulence as turbulence

    if turbulence.hanna_profiles is None:
        pytest.skip('Numba is optional')
    n = 200
    rng = np.random.default_rng(15)
    z = np.r_[0., .001, .01, np.geomspace(.02, 1200., n - 5), 1000., 1000.01]
    shape = (7, 2, 2)
    heights = np.broadcast_to(np.geomspace(10., 15000., 7)[:, None, None], shape)
    args = dict(x_indices=np.zeros(n, int), y_indices=np.zeros(n, int),
                z_particles=z, p_particles=np.full(n, 9e4), pblh_at_particles=np.full(n, 1000.),
                u_3d=heights*.01, v_3d=heights*.005, height_3d=heights, rho_vals=np.ones(shape),
                T_surface=np.full(n, 290.), heatflux_particles=np.full(n, heat),
                latitude=np.full(n, 45.), ustar_at_particles=rng.uniform(.01, .5, n),
                surface_roughness_particles=np.full(n, .1))
    actual = turbulence.calculate_turbulence_at_particles(**args)
    monkeypatch.setattr(turbulence, 'hanna_profiles', None)
    expected = turbulence.calculate_turbulence_at_particles(**args)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)


def test_fused_particle_motion_matches_numpy_updates(monkeypatch):
    from tulip._accelerated import advance_particles
    import tulip.turbulence as turbulence
    from tulip.utils import advect_spherical

    if advance_particles is None:
        pytest.skip('Numba is optional')
    # Include source/PBL boundaries, different stability length scales, missing
    # PBL heights and a final fractional clock step. Random draws are fixed.
    rng = np.random.default_rng(78)
    n = 500
    lon, lat = rng.uniform(80., 100., n), rng.uniform(10., 70., n)
    z = rng.uniform(0., 10000., n)
    u, v, w, um, vm, wm = rng.normal(size=(6, n))
    su2, sv2, sw2 = rng.uniform(.001, 4., (3, n))
    tu, tv, tw = rng.uniform(30., 500., (3, n))
    gradient = rng.normal(0., .001, n)
    drift = rng.normal(0., .01, n)
    h = np.resize([np.nan, 0., -1., 50., 1000.], n)
    remaining = rng.uniform(.0001, 300., n)
    noise = rng.normal(size=(6, n))
    actual = advance_particles(lon, lat, z, u, v, w, su2, sv2, sw2, tu, tv, tw,
                               gradient, um, vm, wm, drift, h, remaining, 120., 100., noise)
    sigma = np.sqrt(sw2)
    speed = abs(w) + abs(wm) + 3.*sigma
    depth = np.minimum(np.where(np.isfinite(h) & (h > 0.), h, 100.), 100.)
    step = np.minimum.reduce([remaining, np.full(n, 120.), .1*sigma/(abs(gradient)*speed),
                              .2*sigma/abs(drift), .25*depth/speed])
    near = (z < speed*step) | (np.isfinite(h) & (abs(z-h) < speed*step))
    step = np.where(near, np.minimum(step, .1*tw), step)
    c, s = um/np.hypot(um, vm), vm/np.hypot(um, vm)
    monkeypatch.setattr(turbulence, 'integrate_ou', None)
    along, da = turbulence.integrate_ornstein_uhlenbeck(c*u+s*v, su2, tu, step, *noise[:2])
    cross, dc = turbulence.integrate_ornstein_uhlenbeck(-s*u+c*v, sv2, tv, step, *noise[2:4])
    wnew, dz = turbulence.integrate_ornstein_uhlenbeck(w, sw2, tw, step, *noise[4:], drift)
    newlon, newlat = advect_spherical(lon, lat, -um*step+c*da-s*dc, -vm*step+s*da+c*dc)
    expected = step, c*along-s*cross, s*along+c*cross, wnew, dz, newlon, newlat
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=5e-11)


def test_ou_retains_multidimensional_broadcasting(monkeypatch):
    import tulip.turbulence as turbulence

    args = (np.array([.1, .2]), np.array([[.25], [1.]]), 30., 10.,
            np.array([.3, -.4]), np.array([-.2, .1]))
    actual = turbulence.integrate_ornstein_uhlenbeck(*args)
    monkeypatch.setattr(turbulence, 'integrate_ou', None)
    for a, b in zip(actual, turbulence.integrate_ornstein_uhlenbeck(*args)):
        assert a.shape == (2, 2)
        np.testing.assert_array_equal(a, b)



@pytest.mark.parametrize('bounds, layer, ztop', [
    ((10., 11., 80., 81.), 100., 1500.),
    ((10, 11, 80, 81), 100., 1500.),  # Example/Slurm bounds are Python ints.
    ((10., 11, 80, 81.), 100, 1500),
    ((np.int32(10), np.int32(11), np.int64(80), np.int64(81)),
     np.int32(100), np.int64(1500)),
])
def test_fused_boundaries_and_residence_match_reference(monkeypatch, bounds, layer, ztop):
    from tulip._accelerated import finish_particles
    import tulip.footprint as footprint
    from tulip.footprint import FootprintGrid, _record_reflected_segment
    from tulip.transport import pbl_boundary_interaction

    if finish_particles is None:
        pytest.skip('Numba is optional')
    rng = np.random.default_rng(315)
    n = 700
    lon, lat = rng.uniform(80., 81., n), rng.uniform(10., 11., n)
    z = rng.uniform(0., 1200., n)
    newlon, newlat = lon+rng.normal(0., .5, n), lat+rng.normal(0., .5, n)
    unew, vnew, wnew = rng.normal(size=(3, n))
    dz = rng.normal(0., 1000., n)
    wm = rng.normal(size=n)
    h = np.resize([np.nan, 0., 50., 1000.], n)
    below, above = rng.uniform(.01, 2., (2, n))
    step = rng.uniform(.1, 100., n)
    density = rng.uniform(.1, 1.5, n)
    pending = np.arange(n)
    a = FootprintGrid(bounds[:2], bounds[2:], .1, .1)
    b = FootprintGrid(bounds[:2], bounds[2:], .1, .1)
    state = [np.zeros(n) for _ in range(7)] + [np.ones(n, bool)]
    clocks = rng.uniform(0., 100., n)
    state[6][:] = clocks
    actual_pending = finish_particles(
        a.footprint, lon, lat, z, newlon, newlat, unew, vnew, wnew.copy(), dz,
        wm, h, below, above, step, density, n, layer, ztop,
        *bounds, .1, .1, pending, *state, 300.)
    interface = np.where(np.isfinite(h) & (h > 0.), h, np.inf)
    path_w = dz/step
    candidates = ((z <= interface) & (z+dz > interface)) | ((z >= interface) & (z+dz < interface))
    fraction = np.ones(n)
    fraction[candidates] = np.clip((h[candidates]-z[candidates])/dz[candidates], 0., 1.)
    zt, mapped_w, transmitted = pbl_boundary_interaction(z, path_w, interface, below, above, step)
    ratio = np.where(path_w > 0., above/below, below/above)
    expected_w = np.where(candidates & transmitted, mapped_w+(wnew-path_w)*ratio,
                          np.where(candidates, -wnew, wnew))
    raw = zt-wm*step
    latb, lonb = lat+fraction*(newlat-lat), lon+fraction*(newlon-lon)
    rawb = np.where(candidates, h-wm*step*fraction, raw)
    alive = np.ones(n, bool)
    rate = .029/(layer*density*n)
    monkeypatch.setattr(footprint, 'accumulate_segments', None)
    _record_reflected_segment(b, (lat, lon, z), (latb, lonb, rawb), step*fraction,
                              rate, alive, layer, ztop)
    _record_reflected_segment(b, (latb, lonb, rawb), (newlat, newlon, raw), step*(1.-fraction),
                              rate, alive, layer, ztop)
    expected_w = np.where(raw < 0., -expected_w, expected_w)
    for astate, expected in zip(state, (newlon, newlat, abs(raw), unew, vnew, expected_w,
                                        np.minimum(300., clocks+step), alive)):
        np.testing.assert_allclose(astate, expected, rtol=1e-12, atol=1e-11)
    np.testing.assert_array_equal(actual_pending, np.flatnonzero(alive & (clocks+step < 300.)))
    np.testing.assert_allclose(a.footprint, b.footprint, rtol=1e-11, atol=1e-14)
