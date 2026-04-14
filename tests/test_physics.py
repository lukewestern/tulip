import numpy as np
import pytest

from tulip.transport import (
    pbl_boundary_interaction_sigma_w_critical,
    vertical_boundary_reflection,
)
from tulip.turbulence import (
    calculate_drift_correction_hanna,
    calculate_turbulence_at_particles,
    calculate_mesoscale_turbulence,
)


def _make_drift_test_fields(heights):
    height_vals = np.zeros((len(heights), 3, 3), dtype=float)
    rho_vals = np.zeros_like(height_vals)
    press_vals = np.zeros_like(height_vals)
    u_3d = np.zeros_like(height_vals)
    v_3d = np.zeros_like(height_vals)

    for k, height in enumerate(heights):
        height_vals[k, :, :] = height
        rho_vals[k, :, :] = 1.3 - 0.05 * k
        press_vals[k, :, :] = 100000.0 - 5000.0 * k

        y_idx, x_idx = np.indices((3, 3))
        u_3d[k, :, :] = 5.0 * k + x_idx + 0.5 * y_idx
        v_3d[k, :, :] = 2.0 * k + 0.25 * x_idx - y_idx

    pblh_xy = np.ones((3, 3), dtype=float) * 1000.0
    ustar_xy = np.ones((3, 3), dtype=float) * 0.3
    t_surface_xy = np.ones((3, 3), dtype=float) * 290.0

    return height_vals, press_vals, rho_vals, u_3d, v_3d, pblh_xy, ustar_xy, t_surface_xy


def test_pbl_interaction_upward_crossing_transmits_when_above_critical_speed():
    z = np.array([90.0])
    w = np.array([6.0])
    pblh = np.array([100.0])
    sigma_w_below = np.array([2.0])

    w_new, crossed = pbl_boundary_interaction_sigma_w_critical(
        z=z,
        w_turb=w,
        pblh=pblh,
        sigma_w_below=sigma_w_below,
        dt=2.0,
        sigma_w_ft=1.0,
        handle_pbl_jump="fixed_ratio",
    )

    assert crossed[0]
    assert w_new[0] == pytest.approx(3.0)


def test_pbl_interaction_upward_crossing_reflects_when_below_critical_speed():
    z = np.array([90.0])
    w = np.array([2.0])
    pblh = np.array([100.0])
    sigma_w_below = np.array([2.0])

    w_new, crossed = pbl_boundary_interaction_sigma_w_critical(
        z=z,
        w_turb=w,
        pblh=pblh,
        sigma_w_below=sigma_w_below,
        dt=6.0,
        sigma_w_ft=1.0,
        handle_pbl_jump="fixed_ratio",
    )

    assert not crossed[0]
    assert w_new[0] == pytest.approx(-2.0)


def test_pbl_interaction_downward_crossing_transmit_and_reflect_cases():
    z = np.array([110.0, 110.0])
    w = np.array([-6.0, -2.0])
    pblh = np.array([100.0, 100.0])
    sigma_w_below = np.array([1.0, 1.0])

    w_new, crossed = pbl_boundary_interaction_sigma_w_critical(
        z=z,
        w_turb=w,
        pblh=pblh,
        sigma_w_below=sigma_w_below,
        dt=6.0,
        sigma_w_ft=2.0,
        handle_pbl_jump="fixed_ratio",
    )

    assert crossed[0]
    assert not crossed[1]
    assert w_new[0] == pytest.approx(-3.0)
    assert w_new[1] == pytest.approx(2.0)


def test_vertical_boundary_reflection_ground_bounce_applies_position_and_energy_loss():
    z = np.array([0.5, 5.0])
    w = np.array([-4.0, -1.0])

    z_new, w_new = vertical_boundary_reflection(z.copy(), w.copy(), ztop=10.0)

    assert z_new[0] == pytest.approx(1.5)
    assert w_new[0] == pytest.approx(2.8)
    assert z_new[1] == pytest.approx(5.0)
    assert w_new[1] == pytest.approx(-1.0)


def test_turbulence_default_scheme_returns_expected_constants():
    n = 4
    x_idx = np.array([0, 0, 0, 0], dtype=int)
    y_idx = np.array([0, 0, 0, 0], dtype=int)
    z = np.array([10.0, 20.0, 30.0, 40.0])
    p = np.array([100000.0, 100000.0, 100000.0, 100000.0])
    pblh = np.array([500.0, 500.0, 500.0, 500.0])
    u_3d = np.zeros((3, 2, 2), dtype=float)
    v_3d = np.zeros((3, 2, 2), dtype=float)
    height_3d = np.ones((3, 2, 2), dtype=float) * 100.0
    rho_vals = np.ones((3, 2, 2), dtype=float) * 1.2
    t_surface = np.ones(n, dtype=float) * 290.0
    heatflux = np.zeros(n, dtype=float)
    latitude = np.ones(n, dtype=float) * 45.0
    ustar = np.ones(n, dtype=float) * 0.3
    z0 = np.ones(n, dtype=float) * 0.1

    sigma2_u, sigma2_v, sigma2_w, tau_u, tau_v, tau_w = calculate_turbulence_at_particles(
        x_indices=x_idx,
        y_indices=y_idx,
        z_particles=z,
        p_particles=p,
        pblh_at_particles=pblh,
        u_3d=u_3d,
        v_3d=v_3d,
        height_3d=height_3d,
        rho_vals=rho_vals,
        T_surface=t_surface,
        heatflux_particles=heatflux,
        latitude=latitude,
        ustar_at_particles=ustar,
        surface_roughness_particles=z0,
        scheme="default",
    )

    assert np.allclose(sigma2_u, 1.5**2)
    assert np.allclose(sigma2_v, 1.5**2)
    assert np.allclose(sigma2_w, 0.5**2)
    assert np.allclose(tau_u, 300.0)
    assert np.allclose(tau_v, 300.0)
    assert np.allclose(tau_w, 300.0)


def test_turbulence_hanna_returns_positive_finite_values_for_bl_and_ft_particles():
    x_idx = np.array([1, 1], dtype=int)
    y_idx = np.array([1, 1], dtype=int)
    z = np.array([100.0, 2000.0])
    p = np.array([900.0, 500.0])
    pblh = np.array([1000.0, 1000.0])

    u_3d = np.zeros((3, 3, 3), dtype=float)
    v_3d = np.zeros((3, 3, 3), dtype=float)
    height_3d = np.array(
        [
            np.ones((3, 3)) * 3000.0,
            np.ones((3, 3)) * 1500.0,
            np.ones((3, 3)) * 100.0,
        ]
    )
    rho_vals = np.ones((3, 3, 3), dtype=float) * 1.2
    t_surface = np.array([290.0, 290.0])
    heatflux = np.array([0.0, 0.0])
    latitude = np.array([45.0, 45.0])
    ustar = np.array([0.3, 0.3])
    z0 = np.array([0.1, 0.1])

    sigma2_u, sigma2_v, sigma2_w, tau_u, tau_v, tau_w = calculate_turbulence_at_particles(
        x_indices=x_idx,
        y_indices=y_idx,
        z_particles=z,
        p_particles=p,
        pblh_at_particles=pblh,
        u_3d=u_3d,
        v_3d=v_3d,
        height_3d=height_3d,
        rho_vals=rho_vals,
        T_surface=t_surface,
        heatflux_particles=heatflux,
        latitude=latitude,
        ustar_at_particles=ustar,
        surface_roughness_particles=z0,
        scheme="hanna",
        lev_coords=np.array([1000.0, 800.0, 600.0]),
        x_coords=np.array([0.0, 1.0, 2.0]),
        y_coords=np.array([0.0, 1.0, 2.0]),
    )

    for arr in (sigma2_u, sigma2_v, sigma2_w, tau_u, tau_v, tau_w):
        assert np.all(np.isfinite(arr))
        assert np.all(arr > 0.0)


def test_mesoscale_turbulence_constant_wind_has_zero_variance_without_floor():
    x_idx = np.array([1, 2], dtype=int)
    y_idx = np.array([1, 2], dtype=int)
    lev_idx = np.array([0, 0], dtype=int)

    u_3d = np.ones((1, 5, 5), dtype=float) * 7.0
    v_3d = np.ones((1, 5, 5), dtype=float) * -3.0

    sigma2_u, sigma2_v, sigma2_w = calculate_mesoscale_turbulence(
        x_indices=x_idx,
        y_indices=y_idx,
        z_current=np.array([100.0, 200.0]),
        u_3d=u_3d,
        v_3d=v_3d,
        lev_indices=lev_idx,
        turbmeso=0.5,
        window_size=3,
    )

    assert np.allclose(sigma2_u, 0.0)
    assert np.allclose(sigma2_v, 0.0)
    assert np.allclose(sigma2_w, 0.0)


def test_mesoscale_turbulence_applies_vertical_decay_and_floor():
    x_idx = np.array([2, 2], dtype=int)
    y_idx = np.array([2, 2], dtype=int)
    lev_idx = np.array([0, 0], dtype=int)

    base = np.arange(25, dtype=float).reshape(5, 5)
    u_3d = base[np.newaxis, :, :]
    v_3d = (base * 0.5)[np.newaxis, :, :]
    z_current = np.array([0.0, 1000.0])

    sigma2_u, sigma2_v, sigma2_w = calculate_mesoscale_turbulence(
        x_indices=x_idx,
        y_indices=y_idx,
        z_current=z_current,
        u_3d=u_3d,
        v_3d=v_3d,
        lev_indices=lev_idx,
        turbmeso=1.0,
        window_size=3,
        z_decay_m=500.0,
        min_sigma_m=0.1,
    )

    assert sigma2_u[1] <= sigma2_u[0]
    assert sigma2_v[1] <= sigma2_v[0]
    assert np.all(sigma2_u >= 0.01)
    assert np.all(sigma2_v >= 0.01)
    assert np.allclose(sigma2_w, 0.25 * (sigma2_u + sigma2_v))


def test_mesoscale_turbulence_rejects_even_window_size():
    with pytest.raises(AssertionError):
        calculate_mesoscale_turbulence(
            x_indices=np.array([0]),
            y_indices=np.array([0]),
            z_current=np.array([0.0]),
            u_3d=np.zeros((1, 3, 3)),
            v_3d=np.zeros((1, 3, 3)),
            lev_indices=np.array([0]),
            window_size=2,
        )


@pytest.mark.parametrize(
    ("heat_flux", "label"),
    [(-100.0, "stable"), (0.1, "neutral"), (100.0, "unstable")],
)
def test_drift_correction_hanna_boundary_layer_branches_return_finite_values(heat_flux, label):
    (
        height_vals,
        press_vals,
        rho_vals,
        u_3d,
        v_3d,
        pblh_xy,
        ustar_xy,
        t_surface_xy,
    ) = _make_drift_test_fields([1200.0, 900.0, 600.0, 300.0])

    drift = calculate_drift_correction_hanna(
        x_indices=np.array([1]),
        y_indices=np.array([1]),
        lev_indices=np.array([2]),
        height_vals=height_vals,
        press_vals=press_vals,
        rho_vals=rho_vals,
        u_3d=u_3d,
        v_3d=v_3d,
        pblh_xy=pblh_xy,
        lat_location=45.0,
        ustar_xy=ustar_xy,
        H_xy=np.ones((3, 3), dtype=float) * heat_flux,
        T_surface_xy=t_surface_xy,
        x_coords=np.array([0.0, 1.0, 2.0]),
        y_coords=np.array([0.0, 1.0, 2.0]),
    )

    assert drift.shape == (1,), label
    assert np.all(np.isfinite(drift)), label


def test_drift_correction_hanna_boundary_layer_regimes_produce_distinct_results():
    (
        height_vals,
        press_vals,
        rho_vals,
        u_3d,
        v_3d,
        pblh_xy,
        ustar_xy,
        t_surface_xy,
    ) = _make_drift_test_fields([1200.0, 900.0, 600.0, 300.0])

    def run_for_heat_flux(heat_flux):
        return calculate_drift_correction_hanna(
            x_indices=np.array([1]),
            y_indices=np.array([1]),
            lev_indices=np.array([2]),
            height_vals=height_vals,
            press_vals=press_vals,
            rho_vals=rho_vals,
            u_3d=u_3d,
            v_3d=v_3d,
            pblh_xy=pblh_xy,
            lat_location=45.0,
            ustar_xy=ustar_xy,
            H_xy=np.ones((3, 3), dtype=float) * heat_flux,
            T_surface_xy=t_surface_xy,
            x_coords=np.array([0.0, 1.0, 2.0]),
            y_coords=np.array([0.0, 1.0, 2.0]),
        )[0]

    stable = run_for_heat_flux(-100.0)
    neutral = run_for_heat_flux(0.1)
    unstable = run_for_heat_flux(100.0)

    assert not np.isclose(stable, neutral)
    assert not np.isclose(neutral, unstable)
    assert not np.isclose(stable, unstable)


def test_drift_correction_hanna_free_troposphere_branch_returns_finite_nonzero_value():
    (
        height_vals,
        press_vals,
        rho_vals,
        u_3d,
        v_3d,
        pblh_xy,
        ustar_xy,
        t_surface_xy,
    ) = _make_drift_test_fields([3000.0, 2500.0, 2000.0, 1500.0])

    drift = calculate_drift_correction_hanna(
        x_indices=np.array([1]),
        y_indices=np.array([1]),
        lev_indices=np.array([2]),
        height_vals=height_vals,
        press_vals=press_vals,
        rho_vals=rho_vals,
        u_3d=u_3d,
        v_3d=v_3d,
        pblh_xy=pblh_xy,
        lat_location=45.0,
        ustar_xy=ustar_xy,
        H_xy=np.ones((3, 3), dtype=float) * 10.0,
        T_surface_xy=t_surface_xy,
        x_coords=np.array([0.0, 1.0, 2.0]),
        y_coords=np.array([0.0, 1.0, 2.0]),
    )

    assert drift.shape == (1,)
    assert np.isfinite(drift[0])
    assert drift[0] != pytest.approx(0.0)


def test_drift_correction_hanna_handles_nearly_zero_vertical_spacing_without_nan():
    (
        height_vals,
        press_vals,
        rho_vals,
        u_3d,
        v_3d,
        pblh_xy,
        ustar_xy,
        t_surface_xy,
    ) = _make_drift_test_fields([1200.0, 600.0, 600.0 + 1e-12, 300.0])

    drift = calculate_drift_correction_hanna(
        x_indices=np.array([1]),
        y_indices=np.array([1]),
        lev_indices=np.array([1]),
        height_vals=height_vals,
        press_vals=press_vals,
        rho_vals=rho_vals,
        u_3d=u_3d,
        v_3d=v_3d,
        pblh_xy=pblh_xy,
        lat_location=45.0,
        ustar_xy=ustar_xy,
        H_xy=np.ones((3, 3), dtype=float) * -100.0,
        T_surface_xy=t_surface_xy,
        x_coords=np.array([0.0, 1.0, 2.0]),
        y_coords=np.array([0.0, 1.0, 2.0]),
    )

    assert drift.shape == (1,)
    assert np.isfinite(drift[0])