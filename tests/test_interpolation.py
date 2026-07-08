import numpy as np
import pytest

from tulip.footprint import _interpolate_met_to_particle_locations
from tulip.meteorology import MetDataCache
from tulip.utils import (
    bilinear_interpolate_2d,
    get_bilinear_indices_and_weights,
    interpolate_vertical_log_linear,
)


def _make_met_day(times_3d, times_2d, u_vals, pblh_vals):
    """Build a minimal synthetic MetDataCache day payload."""
    times_3d = np.asarray(times_3d, dtype="datetime64[ns]")
    times_2d = np.asarray(times_2d, dtype="datetime64[ns]")

    u_vals = np.asarray(u_vals, dtype=np.float32)
    pblh_vals = np.asarray(pblh_vals, dtype=np.float32)

    n3 = len(times_3d)
    n2 = len(times_2d)
    shape3 = (n3, 1, 1, 1)
    shape2 = (n2, 1, 1)

    u_data = u_vals.reshape(shape3)

    # Populate all required fields with simple deterministic values.
    data = {
        "u_data": u_data,
        "v_data": np.zeros(shape3, dtype=np.float32),
        "omega_data": np.zeros(shape3, dtype=np.float32),
        "T_data": np.ones(shape3, dtype=np.float32) * 300.0,
        "Ts_data": np.ones(shape2, dtype=np.float32) * 290.0,
        "ps_data": np.ones(shape3, dtype=np.float32) * 100000.0,
        "pblh_data": pblh_vals.reshape(shape2),
        "phis_data": np.zeros(shape2, dtype=np.float32),
        "ustar_data": np.ones(shape2, dtype=np.float32) * 0.3,
        "heatflux_data": np.ones(shape2, dtype=np.float32) * 10.0,
        "sourfaceroughness_data": np.ones(shape2, dtype=np.float32) * 0.1,
        "H_data": np.ones(shape3, dtype=np.float32) * 1000.0,
        "PL_data": np.ones(shape3, dtype=np.float32) * 90000.0,
        "times_3d": times_3d,
        "times_3d_ns": times_3d.astype(np.int64),
        "times_2d": times_2d,
        "times_2d_ns": times_2d.astype(np.int64),
        "n_times_3d": n3,
        "n_times_2d": n2,
    }
    return data


def test_met_cache_same_day_midpoint_interpolation(monkeypatch):
    cache = MetDataCache("", "", "", 0.0, 1.0, 0.0, 1.0)

    current_day = _make_met_day(
        times_3d=["2020-01-07T00:00:00", "2020-01-07T12:00:00"],
        times_2d=["2020-01-07T00:00:00", "2020-01-07T12:00:00"],
        u_vals=[10.0, 30.0],
        pblh_vals=[200.0, 400.0],
    )

    monkeypatch.setattr(cache, "_load_data_for_date", lambda _: current_day)

    out = cache.get_interpolated_data(np.datetime64("2020-01-07T06:00:00"))
    u_interp = out[0]
    pblh_interp = out[7]

    assert u_interp[0, 0, 0] == pytest.approx(20.0)
    assert pblh_interp[0, 0] == pytest.approx(300.0)


def test_met_cache_exact_timestamp_uses_single_slice(monkeypatch):
    cache = MetDataCache("", "", "", 0.0, 1.0, 0.0, 1.0)

    current_day = _make_met_day(
        times_3d=["2020-01-07T00:00:00", "2020-01-07T12:00:00"],
        times_2d=["2020-01-07T00:00:00", "2020-01-07T12:00:00"],
        u_vals=[10.0, 30.0],
        pblh_vals=[200.0, 400.0],
    )

    monkeypatch.setattr(cache, "_load_data_for_date", lambda _: current_day)

    out = cache.get_interpolated_data(np.datetime64("2020-01-07T12:00:00"))
    u_interp = out[0]
    pblh_interp = out[7]

    assert u_interp[0, 0, 0] == pytest.approx(30.0)
    assert pblh_interp[0, 0] == pytest.approx(400.0)


def test_met_cache_cross_day_forward_interpolation(monkeypatch):
    cache = MetDataCache("", "", "", 0.0, 1.0, 0.0, 1.0)

    day7 = _make_met_day(
        times_3d=["2020-01-07T18:00:00"],
        times_2d=["2020-01-07T18:00:00"],
        u_vals=[10.0],
        pblh_vals=[100.0],
    )
    day8 = _make_met_day(
        times_3d=["2020-01-08T06:00:00"],
        times_2d=["2020-01-08T06:00:00"],
        u_vals=[30.0],
        pblh_vals=[300.0],
    )

    data_map = {"20200107": day7, "20200108": day8}
    monkeypatch.setattr(cache, "_load_data_for_date", lambda date_str: data_map[date_str])

    out = cache.get_interpolated_data(np.datetime64("2020-01-07T21:00:00"))
    u_interp = out[0]
    pblh_interp = out[7]

    # 21:00 is 25% of the way from 18:00 to next-day 06:00.
    assert u_interp[0, 0, 0] == pytest.approx(15.0)
    assert pblh_interp[0, 0] == pytest.approx(150.0)


def test_met_cache_cross_day_backward_interpolation(monkeypatch):
    cache = MetDataCache("", "", "", 0.0, 1.0, 0.0, 1.0)

    day6 = _make_met_day(
        times_3d=["2020-01-06T18:00:00"],
        times_2d=["2020-01-06T18:00:00"],
        u_vals=[10.0],
        pblh_vals=[100.0],
    )
    day7 = _make_met_day(
        times_3d=["2020-01-07T06:00:00"],
        times_2d=["2020-01-07T06:00:00"],
        u_vals=[30.0],
        pblh_vals=[300.0],
    )

    data_map = {"20200106": day6, "20200107": day7}
    monkeypatch.setattr(cache, "_load_data_for_date", lambda date_str: data_map[date_str])

    out = cache.get_interpolated_data(np.datetime64("2020-01-07T00:00:00"))
    u_interp = out[0]
    pblh_interp = out[7]

    # 00:00 is midpoint between prev-day 18:00 and current-day 06:00.
    assert u_interp[0, 0, 0] == pytest.approx(20.0)
    assert pblh_interp[0, 0] == pytest.approx(200.0)


def test_met_cache_missing_adjacent_day_falls_back_to_edge(monkeypatch):
    cache = MetDataCache("", "", "", 0.0, 1.0, 0.0, 1.0)

    day7 = _make_met_day(
        times_3d=["2020-01-07T00:00:00", "2020-01-07T12:00:00"],
        times_2d=["2020-01-07T00:00:00", "2020-01-07T12:00:00"],
        u_vals=[10.0, 30.0],
        pblh_vals=[200.0, 400.0],
    )

    def loader(date_str):
        if date_str == "20200107":
            return day7
        raise FileNotFoundError(date_str)

    monkeypatch.setattr(cache, "_load_data_for_date", loader)

    out = cache.get_interpolated_data(np.datetime64("2020-01-07T23:00:00"))
    u_interp = out[0]
    pblh_interp = out[7]

    assert u_interp[0, 0, 0] == pytest.approx(30.0)
    assert pblh_interp[0, 0] == pytest.approx(400.0)


def test_vertical_log_linear_interpolation_between_levels_matches_expected():
    # Decreasing heights with level index, matching model convention.
    height_3d = np.array([[[1000.0]], [[100.0]]])
    field_3d = np.array([[[10.0]], [[20.0]]])

    interp, lev_below = interpolate_vertical_log_linear(
        field_3d=field_3d,
        height_3d=height_3d,
        z_particles=np.array([316.227766]),  # geometric mean of 1000 and 100
        x_indices=np.array([0]),
        y_indices=np.array([0]),
    )

    assert lev_below[0] == 1
    assert interp[0] == pytest.approx(15.0, abs=1e-5)


def test_vertical_log_linear_above_top_uses_top_level_value():
    height_3d = np.array([[[1000.0]], [[100.0]]])
    field_3d = np.array([[[10.0]], [[20.0]]])

    interp, lev_below = interpolate_vertical_log_linear(
        field_3d=field_3d,
        height_3d=height_3d,
        z_particles=np.array([2000.0]),
        x_indices=np.array([0]),
        y_indices=np.array([0]),
    )

    assert lev_below[0] == 0
    assert interp[0] == pytest.approx(10.0)


def test_vertical_log_linear_below_surface_extrapolates_without_nan():
    height_3d = np.array([[[1000.0]], [[100.0]]])
    field_3d = np.array([[[10.0]], [[20.0]]])

    interp, lev_below = interpolate_vertical_log_linear(
        field_3d=field_3d,
        height_3d=height_3d,
        z_particles=np.array([10.0]),
        x_indices=np.array([0]),
        y_indices=np.array([0]),
    )

    assert lev_below[0] == 1
    assert np.isfinite(interp[0])


def test_bilinear_interpolation_reproduces_linear_plane_exactly():
    lat = np.array([0.0, 1.0])
    lon = np.array([0.0, 1.0])

    # f(lat, lon) = 2*lat + 3*lon + 5
    field = np.array(
        [
            [5.0, 8.0],
            [7.0, 10.0],
        ]
    )

    lat_idx0, lat_idx1, lat_w = get_bilinear_indices_and_weights(
        values=np.array([0.25]),
        coords=lat,
        coord_min=0.0,
        coord_max=1.0,
        n_coords=2,
    )
    lon_idx0, lon_idx1, lon_w = get_bilinear_indices_and_weights(
        values=np.array([0.75]),
        coords=lon,
        coord_min=0.0,
        coord_max=1.0,
        n_coords=2,
    )

    out = bilinear_interpolate_2d(field, lat_idx0, lat_idx1, lon_idx0, lon_idx1, lat_w, lon_w)
    assert out[0] == pytest.approx(2.0 * 0.25 + 3.0 * 0.75 + 5.0)


def test_bilinear_interpolation_constant_field_stays_constant():
    field = np.ones((2, 2), dtype=float) * 42.0

    out = bilinear_interpolate_2d(
        field_2d=field,
        lat_idx0=np.array([0, 0]),
        lat_idx1=np.array([1, 1]),
        lon_idx0=np.array([0, 0]),
        lon_idx1=np.array([1, 1]),
        lat_weight=np.array([0.1, 0.9]),
        lon_weight=np.array([0.8, 0.2]),
    )

    assert np.allclose(out, 42.0)


def test_interpolate_met_to_particle_locations_nearest_path():
    spatial_cache = {
        "lat_coords": np.array([0.0, 1.0]),
        "lon_coords": np.array([0.0, 1.0]),
        "lat_min": 0.0,
        "lat_max": 1.0,
        "lon_min": 0.0,
        "lon_max": 1.0,
        "nlat": 2,
        "nlon": 2,
        "dlat": 1.0,
        "dlon": 1.0,
    }

    # level 0 is aloft, level 1 is near surface
    height_3d = np.array([
        [[1000.0, 1000.0], [1000.0, 1000.0]],
        [[100.0, 100.0], [100.0, 100.0]],
    ])

    u_3d = np.array([
        [[10.0, 11.0], [12.0, 13.0]],
        [[20.0, 21.0], [22.0, 23.0]],
    ])
    v_3d = u_3d + 100.0
    omega_3d = u_3d + 200.0
    T_3d = u_3d + 300.0
    PL_3d = u_3d + 90000.0

    pblh_xy = np.array([[100.0, 200.0], [300.0, 400.0]])
    ustar_xy = np.array([[1.0, 2.0], [3.0, 4.0]])
    Ts_xy = np.array([[280.0, 281.0], [282.0, 283.0]])
    heatflux_xy = np.array([[5.0, 6.0], [7.0, 8.0]])
    surface_roughness_xy = np.array([[0.1, 0.2], [0.3, 0.4]])

    current_lats = np.array([0.1, 0.9])
    current_lons = np.array([0.1, 0.9])
    z_current = np.array([950.0, 150.0])

    (
        x_indices,
        y_indices,
        lev_indices,
        p_particles,
        u_vals_interp,
        v_vals_interp,
        omega_result,
        T_result,
        ustar_particles,
        heatflux_particles,
        surface_roughness_particles,
        T_surface,
        pblh_at_particles,
    ) = _interpolate_met_to_particle_locations(
        spatial_interp="nearest",
        spatial_cache=spatial_cache,
        current_lats=current_lats,
        current_lons=current_lons,
        z_current=z_current,
        u_3d=u_3d,
        v_3d=v_3d,
        omega_3d=omega_3d,
        T_3d=T_3d,
        height_3d=height_3d,
        PL_3d=PL_3d,
        pblh_xy=pblh_xy,
        ustar_xy=ustar_xy,
        Ts_xy=Ts_xy,
        heatflux_xy=heatflux_xy,
        surface_roughness_xy=surface_roughness_xy,
    )

    assert np.array_equal(y_indices, np.array([0, 1]))
    assert np.array_equal(x_indices, np.array([0, 1]))
    assert np.array_equal(lev_indices, np.array([0, 1]))
    assert np.allclose(u_vals_interp, np.array([10.0, 23.0]))
    assert np.allclose(v_vals_interp, np.array([110.0, 123.0]))
    assert np.allclose(omega_result, np.array([210.0, 223.0]))
    assert np.allclose(T_result, np.array([310.0, 323.0]))
    assert np.allclose(p_particles, np.array([90010.0, 90023.0]))
    assert np.allclose(ustar_particles, np.array([1.0, 4.0]))
    assert np.allclose(heatflux_particles, np.array([5.0, 8.0]))
    assert np.allclose(surface_roughness_particles, np.array([0.1, 0.4]))
    assert np.allclose(T_surface, np.array([280.0, 283.0]))
    assert np.allclose(pblh_at_particles, np.array([100.0, 400.0]))


def test_interpolate_met_to_particle_locations_bilinear_path():
    spatial_cache = {
        "lat_coords": np.array([0.0, 1.0]),
        "lon_coords": np.array([0.0, 1.0]),
        "lat_min": 0.0,
        "lat_max": 1.0,
        "lon_min": 0.0,
        "lon_max": 1.0,
        "nlat": 2,
        "nlon": 2,
        "dlat": 1.0,
        "dlon": 1.0,
    }

    height_3d = np.array([
        [[1000.0, 1000.0], [1000.0, 1000.0]],
        [[100.0, 100.0], [100.0, 100.0]],
    ])

    # Use values on the near-surface level with a known linear plane in lat/lon.
    u_3d = np.array([
        [[0.0, 10.0], [20.0, 30.0]],
        [[100.0, 110.0], [120.0, 130.0]],
    ])
    v_3d = u_3d + 1.0
    omega_3d = u_3d + 2.0
    T_3d = u_3d + 3.0
    PL_3d = u_3d + 90000.0

    ustar_xy = np.array([[1.0, 2.0], [3.0, 4.0]])
    heatflux_xy = np.array([[10.0, 20.0], [30.0, 40.0]])
    surface_roughness_xy = np.array([[0.1, 0.2], [0.3, 0.4]])
    Ts_xy = np.array([[280.0, 282.0], [284.0, 286.0]])
    pblh_xy = np.array([[100.0, 200.0], [300.0, 400.0]])

    current_lats = np.array([0.25])
    current_lons = np.array([0.75])
    z_current = np.array([100.0])

    (
        x_indices,
        y_indices,
        lev_indices,
        p_particles,
        u_vals_interp,
        v_vals_interp,
        omega_result,
        T_result,
        ustar_particles,
        heatflux_particles,
        surface_roughness_particles,
        T_surface,
        pblh_at_particles,
    ) = _interpolate_met_to_particle_locations(
        spatial_interp="bilinear",
        spatial_cache=spatial_cache,
        current_lats=current_lats,
        current_lons=current_lons,
        z_current=z_current,
        u_3d=u_3d,
        v_3d=v_3d,
        omega_3d=omega_3d,
        T_3d=T_3d,
        height_3d=height_3d,
        PL_3d=PL_3d,
        pblh_xy=pblh_xy,
        ustar_xy=ustar_xy,
        Ts_xy=Ts_xy,
        heatflux_xy=heatflux_xy,
        surface_roughness_xy=surface_roughness_xy,
    )

    assert np.array_equal(y_indices, np.array([0]))
    assert np.array_equal(x_indices, np.array([0]))
    assert np.array_equal(lev_indices, np.array([1]))
    assert u_vals_interp[0] == pytest.approx(112.5)
    assert v_vals_interp[0] == pytest.approx(113.5)
    assert omega_result[0] == pytest.approx(114.5)
    assert T_result[0] == pytest.approx(115.5)
    assert p_particles[0] == pytest.approx(90112.5)
    assert ustar_particles[0] == pytest.approx(2.25)
    assert heatflux_particles[0] == pytest.approx(22.5)
    assert surface_roughness_particles[0] == pytest.approx(0.225)
    assert T_surface[0] == pytest.approx(282.5)
    assert pblh_at_particles[0] == pytest.approx(225.0)