import numpy as np
import pytest

from tulip.transport import (
    pbl_boundary_interaction,
    vertical_boundary_reflection,
)
from tulip.turbulence import (
    calculate_drift_correction_hanna,
    calculate_turbulence_at_particles,
    calculate_mesoscale_turbulence,
    update_ornstein_uhlenbeck,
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


def test_pbl_interaction_upward_transmission_uses_flux_mapping_at_crossing():
    z = np.array([90.0])
    w = np.array([6.0])
    pblh = np.array([100.0])
    sigma_w_below = np.array([2.0])
    sigma_w_above = np.array([1.0])

    z_new, w_new, crossed = pbl_boundary_interaction(
        z=z,
        w_turb=w,
        pblh=pblh,
        sigma_w_below=sigma_w_below,
        sigma_w_above=sigma_w_above,
        dt=2.0,
    )

    mapped_speed = np.sqrt(1.0 * (6.0**2 / 2.0**2 + np.log(1.0**2 / 2.0**2)))
    assert crossed[0]
    assert w_new[0] == pytest.approx(mapped_speed)
    assert z_new[0] == pytest.approx(100.0 + mapped_speed / 3.0)


def test_pbl_interaction_upward_crossing_reflects_when_below_critical_speed():
    z = np.array([90.0])
    w = np.array([2.0])
    pblh = np.array([100.0])
    sigma_w_below = np.array([2.0])
    sigma_w_above = np.array([1.0])

    z_new, w_new, crossed = pbl_boundary_interaction(
        z=z,
        w_turb=w,
        pblh=pblh,
        sigma_w_below=sigma_w_below,
        sigma_w_above=sigma_w_above,
        dt=6.0,
    )

    assert not crossed[0]
    assert w_new[0] == pytest.approx(-2.0)
    assert z_new[0] == pytest.approx(98.0)


def test_pbl_interaction_downward_crossing_transmit_and_reflect_cases():
    z = np.array([110.0, 110.0])
    w = np.array([-6.0, -2.0])
    pblh = np.array([100.0, 100.0])
    sigma_w_below = np.array([1.0, 1.0])
    sigma_w_above = np.array([2.0, 2.0])

    z_new, w_new, crossed = pbl_boundary_interaction(
        z=z,
        w_turb=w,
        pblh=pblh,
        sigma_w_below=sigma_w_below,
        sigma_w_above=sigma_w_above,
        dt=6.0,
    )

    mapped_speed = np.sqrt(1.0 * (6.0**2 / 2.0**2 + np.log(1.0**2 / 2.0**2)))
    assert crossed[0]
    assert not crossed[1]
    assert w_new[0] == pytest.approx(-mapped_speed)
    assert w_new[1] == pytest.approx(2.0)
    assert z_new[0] == pytest.approx(100.0 - mapped_speed * (6.0 - 10.0 / 6.0))
    assert z_new[1] == pytest.approx(102.0)


def test_pbl_flux_mapping_preserves_uniform_column_density():
    rng = np.random.default_rng(20261215)
    n_particles = 12_000
    domain_height = 10.0
    pblh = domain_height / 2.0
    sigma_w_below = 2.0
    sigma_w_above = 1.0
    tau = 1.0
    dt = 0.01
    decay = np.exp(-dt / tau)

    z = rng.uniform(0.0, domain_height, n_particles)
    sigma = np.where(z <= pblh, sigma_w_below, sigma_w_above)
    w = rng.normal(0.0, sigma)

    for _ in range(3_000):
        sigma = np.where(z <= pblh, sigma_w_below, sigma_w_above)
        w = decay * w + sigma * np.sqrt(1.0 - decay**2) * rng.standard_normal(n_particles)
        z, w, _ = pbl_boundary_interaction(
            z, w, pblh, sigma_w_below, sigma_w_above, dt
        )

        ground_hits = z < 0.0
        z[ground_hits] = -z[ground_hits]
        w[ground_hits] = np.abs(w[ground_hits])
        top_hits = z > domain_height
        z[top_hits] = 2.0 * domain_height - z[top_hits]
        w[top_hits] = -np.abs(w[top_hits])

    counts, _ = np.histogram(z, bins=np.linspace(0.0, domain_height, 11))
    assert np.max(np.abs(counts / np.mean(counts) - 1.0)) < 0.12


def test_vertical_boundary_reflection_ground_bounce_applies_position_and_energy_loss():
    z = np.array([-0.5, 5.0])
    w = np.array([-4.0, -1.0])

    z_new, w_new = vertical_boundary_reflection(z.copy(), w.copy(), ztop=10.0)

    assert z_new[0] == pytest.approx(0.5)
    assert w_new[0] == pytest.approx(4.0)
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

    sigma2_u, sigma2_v, sigma2_w, tau_u, tau_v, tau_w, _ = calculate_turbulence_at_particles(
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

    sigma2_u, sigma2_v, sigma2_w, tau_u, tau_v, tau_w, _ = calculate_turbulence_at_particles(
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


def test_neutral_sigma_gradient_matches_hanna_profile():
    z = np.array([300.0])
    ustar = np.array([0.3])
    latitude = 45.0
    fields = np.zeros((3, 3, 3), dtype=float)
    height = np.broadcast_to(np.array([1000.0, 500.0, 100.0])[:, None, None], fields.shape)

    _, _, sigma2_w, _, _, _, dsigwdz = calculate_turbulence_at_particles(
        x_indices=np.array([1]),
        y_indices=np.array([1]),
        z_particles=z,
        p_particles=np.array([90000.0]),
        pblh_at_particles=np.array([1000.0]),
        u_3d=fields,
        v_3d=fields,
        height_3d=height,
        rho_vals=np.full_like(fields, 1.2),
        T_surface=np.array([290.0]),
        heatflux_particles=np.array([0.0]),
        latitude=latitude,
        ustar_at_particles=ustar,
        surface_roughness_particles=np.array([0.1]),
        scheme="hanna",
    )

    sigma_w = np.sqrt(sigma2_w)
    # Hanna's neutral profile uses the empirical 2e-4 s^-1 coefficient.
    # Its additive 0.01 m/s background has zero derivative.
    expected = -2e-4 * (sigma_w - 0.01) / ustar
    assert dsigwdz[0] == pytest.approx(expected[0], rel=1e-6)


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
    ("sigma2_w_val", "dsigwdz_val", "label"),
    [(0.1, -0.001, "stable"), (0.25, -0.0002, "neutral"), (0.5, 0.001, "unstable")],
)
def test_drift_correction_hanna_boundary_layer_branches_return_finite_values(sigma2_w_val, dsigwdz_val, label):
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
        rho_vals=rho_vals,
        u_3d=u_3d,
        sigma2_w=np.array([sigma2_w_val]),
        dsigwdz=np.array([dsigwdz_val]),
        in_bl=np.array([True]),
        w_turb=np.array([0.0]),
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

    def run_for_sigma(sigma2_w_val, dsigwdz_val):
        return calculate_drift_correction_hanna(
            x_indices=np.array([1]),
            y_indices=np.array([1]),
            lev_indices=np.array([2]),
            height_vals=height_vals,
            rho_vals=rho_vals,
            u_3d=u_3d,
            sigma2_w=np.array([sigma2_w_val]),
            dsigwdz=np.array([dsigwdz_val]),
            in_bl=np.array([True]),
            w_turb=np.array([0.0]),
        )[0]

    stable = run_for_sigma(0.1, -0.001)
    neutral = run_for_sigma(0.25, -0.0002)
    unstable = run_for_sigma(0.5, 0.001)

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
        rho_vals=rho_vals,
        u_3d=u_3d,
        sigma2_w=np.array([0.5]),
        dsigwdz=np.array([0.0]),
        in_bl=np.array([False]),
        w_turb=np.array([0.0]),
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
        rho_vals=rho_vals,
        u_3d=u_3d,
        sigma2_w=np.array([0.25]),
        dsigwdz=np.array([-0.001]),
        in_bl=np.array([True]),
        w_turb=np.array([0.0]),
    )

    assert drift.shape == (1,)
    assert np.isfinite(drift[0])


def test_well_mixed_drift_matches_thomson_velocity_and_density_terms():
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

    kwargs = dict(
        x_indices=np.array([1]),
        y_indices=np.array([1]),
        lev_indices=np.array([2]),
        height_vals=height_vals,
        rho_vals=rho_vals,
        u_3d=u_3d,
        sigma2_w=np.array([0.25]),
        dsigwdz=np.array([-0.001]),
        in_bl=np.array([True]),
    )
    drift_at_zero_w = calculate_drift_correction_hanna(
        **kwargs, w_turb=np.array([0.0])
    )[0]
    drift_at_one_sigma = calculate_drift_correction_hanna(
        **kwargs, w_turb=np.array([0.5])
    )[0]

    rho_gradient = (1.15 - 1.25) / (300.0 - 900.0)
    expected_zero_w = 0.5 * (2.0 * 0.5 * -0.001) + 0.25 * rho_gradient / 1.2
    expected_one_sigma = 0.5 * (1.0 + 1.0) * (2.0 * 0.5 * -0.001) + 0.25 * rho_gradient / 1.2
    assert drift_at_zero_w == pytest.approx(expected_zero_w, abs=1e-8)
    assert drift_at_one_sigma == pytest.approx(expected_one_sigma, abs=1e-8)


@pytest.mark.parametrize("density_amplitude", [0.0, 0.2])
def test_well_mixed_column_preserves_density_weighted_gaussian_velocity(density_amplitude):
    rng = np.random.default_rng(20261215)
    n_particles = 20_000
    domain_height = 10.0
    tau = 1.0
    dt = 0.01
    grid_z = np.linspace(0.0, domain_height, 101)
    height_vals = np.broadcast_to(grid_z[:, None, None], (len(grid_z), 3, 3)).copy()
    rho_profile = 1.0 + density_amplitude * np.cos(2.0 * np.pi * grid_z / domain_height)
    rho_vals = np.broadcast_to(rho_profile[:, None, None], height_vals.shape).copy()
    u_3d = np.zeros_like(height_vals)
    x_indices = np.ones(n_particles, dtype=np.int32)
    y_indices = np.ones(n_particles, dtype=np.int32)
    in_bl = np.ones(n_particles, dtype=bool)

    def sigma_and_gradient(z):
        phase = 2.0 * np.pi * z / domain_height
        sigma = 1.0 + 0.35 * np.cos(phase)
        dsigma_dz = -0.35 * (2.0 * np.pi / domain_height) * np.sin(phase)
        return sigma, dsigma_dz

    target_cdf = rng.uniform(0.0, 1.0, n_particles)
    z = target_cdf * domain_height
    for _ in range(8):
        phase = 2.0 * np.pi * z / domain_height
        cdf = z / domain_height + density_amplitude * np.sin(phase) / (2.0 * np.pi)
        rho = 1.0 + density_amplitude * np.cos(phase)
        z -= (cdf - target_cdf) * domain_height / rho
    sigma, _ = sigma_and_gradient(z)
    w = rng.normal(0.0, sigma)

    for _ in range(2_000):
        sigma, dsigma_dz = sigma_and_gradient(z)
        sigma2 = sigma**2
        lev_indices = np.rint(z / (domain_height / (len(grid_z) - 1))).astype(np.int32)
        drift = calculate_drift_correction_hanna(
            x_indices=x_indices,
            y_indices=y_indices,
            lev_indices=lev_indices,
            height_vals=height_vals,
            rho_vals=rho_vals,
            u_3d=u_3d,
            sigma2_w=sigma2,
            dsigwdz=dsigma_dz,
            in_bl=in_bl,
            w_turb=w,
        )
        w = update_ornstein_uhlenbeck(
            w, sigma2, tau, dt, rng.standard_normal(n_particles), drift=drift
        )
        z = np.mod(z + w * dt, domain_height)

    # The invariant state is proportional to rho(z), with w/sigma(z) standard normal.
    z_bins = np.linspace(0.0, domain_height, 11)
    counts, _ = np.histogram(z, bins=z_bins)
    expected_counts = n_particles * (
        np.diff(z_bins) / domain_height
        + density_amplitude
        / (2.0 * np.pi)
        * (
            np.sin(2.0 * np.pi * z_bins[1:] / domain_height)
            - np.sin(2.0 * np.pi * z_bins[:-1] / domain_height)
        )
    )
    assert np.max(np.abs(counts / expected_counts - 1.0)) < 0.12

    for bin_index in range(len(z_bins) - 1):
        in_bin = (z >= z_bins[bin_index]) & (z < z_bins[bin_index + 1])
        standardized_w = w[in_bin] / sigma_and_gradient(z[in_bin])[0]
        assert abs(np.mean(standardized_w)) < 0.10
        assert np.var(standardized_w) == pytest.approx(1.0, abs=0.12)
