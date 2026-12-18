"""Gaussian Langevin turbulence and Hanna boundary-layer statistics."""

import numpy as np

from .utils import _vertical_brackets
from ._met_fields import as_grid
from ._accelerated import integrate_ou, hanna_profiles


def update_ornstein_uhlenbeck(w, sigma2, tau, dt, noise, drift=0.0):
    """Exact velocity update with coefficients and acceleration frozen over dt."""
    dt = np.asarray(dt, dtype=float)
    tau = np.asarray(tau, dtype=float)
    if np.any(dt < 0) or np.any(tau <= 0) or np.any(np.asarray(sigma2) < 0):
        raise ValueError("dt and variance must be non-negative; tau must be positive")
    q = -np.expm1(-dt / tau)
    return (1.0 - q) * w + np.sqrt(sigma2 * q * (2.0 - q)) * noise + drift * tau * q


def integrate_ornstein_uhlenbeck(w, sigma2, tau, dt, noise, displacement_noise, drift=0.0):
    """Joint exact OU endpoint velocity and time-integrated displacement.

    The two supplied noises must be independent standard normal variates.
    The velocity and displacement innovations share ``noise`` so their
    covariance, ballistic limit, and long-time diffusivity are preserved.
    Spatially varying coefficients still require short transport substeps.
    """
    if integrate_ou is not None and np.ndim(w) == 1:
        values = (w, sigma2, tau, dt, noise, displacement_noise, drift)
        shape = np.broadcast(*values).shape
        if len(shape) == 1:
            inputs = tuple(np.broadcast_to(value, shape) for value in values)
            return integrate_ou(*inputs)
    velocity = update_ornstein_uhlenbeck(w, sigma2, tau, dt, noise, drift)
    tau = np.asarray(tau, dtype=float)
    r = dt / tau
    q = -np.expm1(-r)
    # Series avoid cancellation in the conditional displacement variance.
    small = r < 1e-3
    residual = np.where(small, r**3 / 6.0 * (1.0 - r**2 / 10.0 + 17.0 * r**4 / 1680.0),
                        2.0 * r - 4.0 * np.tanh(r / 2.0))
    r_minus_q = np.where(small, r**2 * (0.5 - r / 6.0 + r**2 / 24.0 - r**3 / 120.0), r - q)
    correlated = np.sqrt(np.maximum(q**3 / (2.0 - q), 0.0))
    displacement = tau * q * w + drift * tau**2 * r_minus_q + np.sqrt(sigma2) * tau * (
        correlated * noise + np.sqrt(np.maximum(residual, 0.0)) * displacement_noise
    )
    return velocity, displacement


def _column_gradient(values, heights):
    """Signed finite differences for columns in either vertical ordering."""
    if len(heights) == 1:
        return np.zeros_like(values, dtype=float)
    k = np.arange(len(heights))
    km, kp = np.maximum(k - 1, 0), np.minimum(k + 1, len(k) - 1)
    dz = heights[kp] - heights[km]
    return np.divide(values[kp] - values[km], dz, out=np.zeros_like(values, dtype=float),
                     where=np.abs(dz) > 1e-8)


def _sample_column(values, heights, z, columns):
    """Piecewise linear value and matching derivative, clamped outside a column."""
    nlev = len(heights)
    if nlev == 1:
        return values[0, columns], np.zeros_like(z, dtype=float)
    k0, k1, _, _ = _vertical_brackets(heights, z, (columns,), include_equal=True)
    z0, z1 = heights[k0, columns], heights[k1, columns]
    dz = z1 - z0
    weight = np.clip(np.divide(z - z0, dz, out=np.zeros_like(z), where=np.abs(dz) > 1e-8), 0., 1.)
    gradient = np.divide(values[k1, columns] - values[k0, columns], dz,
                         out=np.zeros_like(z), where=np.abs(dz) > 1e-8)
    inside = (z >= np.minimum(z0, z1)) & (z <= np.maximum(z0, z1))
    return values[k0, columns] * (1. - weight) + values[k1, columns] * weight, np.where(inside, gradient, 0.)


def calculate_turbulence_at_particles(
    x_indices, y_indices, z_particles, p_particles, pblh_at_particles,
    u_3d, v_3d, height_3d, rho_vals,
    T_surface, heatflux_particles, latitude, ustar_at_particles,
    surface_roughness_particles, lev_coords=None, x_coords=None, y_coords=None,
    scheme='hanna', norm_depth_m=500.0, lat_coords=None, lon_coords=None,
    surface_density=None, column_cache=None,
):
    """Return along-/cross-wind and vertical variances, timescales, and dσw/dz.

    Heights and PBLH are metres AGL, pressure is Pa, sensible heat flux is
    upward-positive W/m². Hanna statistics follow the Gaussian FLEXPART
    ``hanna`` equations (https://github.com/flexpart/flexpart/blob/master/src/hanna.f90).
    Derivatives are taken from the actual returned sigma profile, including
    its 0.01 m/s background. Surface density comes from the lowest height.
    Non-positive/missing PBLH selects free-tropospheric statistics.

    FT dissipation uses deformation/absolute vorticity and vector vertical
    shear over ``norm_depth_m``. It is interpolated in geometric height;
    ``lev_coords`` is retained for API compatibility and never treated as
    pressure. Supply geographic grid coordinates for spherical metrics, or
    Cartesian x/y grid coordinates in metres.

    ``column_cache`` optionally reuses FT sigma profiles on a geographic grid
    within one frozen meteorology interval. Use a fresh dictionary whenever
    meteorology, grid coordinates, or ``norm_depth_m`` change.
    """
    x_idx, y_idx = np.asarray(x_indices, int), np.asarray(y_indices, int)
    z = np.asarray(z_particles, float)
    n = z.size
    if scheme not in ('hanna', 'default'):
        raise ValueError("scheme must be 'hanna' or 'default'")
    if scheme == 'default':
        return (np.full(n, 2.25), np.full(n, 2.25), np.full(n, 0.25),
                np.full(n, 300.), np.full(n, 300.), np.full(n, 300.), np.zeros(n))
    if norm_depth_m <= 0:
        raise ValueError("norm_depth_m must be positive")
    driver_dtype = float if hanna_profiles is None else None
    h = np.broadcast_to(np.asarray(pblh_at_particles, dtype=driver_dtype), (n,))
    H = np.broadcast_to(np.asarray(heatflux_particles, dtype=driver_dtype), (n,))
    temp = np.broadcast_to(np.asarray(T_surface, dtype=driver_dtype), (n,))
    ust = np.broadcast_to(np.asarray(ustar_at_particles, dtype=driver_dtype), (n,))
    lat = np.broadcast_to(np.asarray(latitude, float), (n,))
    # Keep full met grids in their native dtype; gather occupied columns
    # before promoting to double precision inside the particle loop.
    heights = as_grid(height_3d)
    rho = as_grid(rho_vals)
    if surface_density is not None:
        rho_surf = np.broadcast_to(np.asarray(surface_density, dtype=driver_dtype), (n,))
    elif rho.ndim == 3:
        ks = np.argmin(heights[:, y_idx, x_idx], axis=0)
        rho_surf = rho[ks, y_idx, x_idx]
    elif rho.ndim == 2:
        rho_surf = rho[y_idx, x_idx]
    else:
        rho_surf = np.broadcast_to(rho, (n,))
    in_bl = np.isfinite(h) & (h > 0.) & (z <= h)
    if hanna_profiles is not None:
        su, sv, sw, tu, tv, tw, grad = hanna_profiles(z, h, ust, H, temp, rho_surf)
    else:
        ust = np.maximum(ust, 1e-4)
        if np.any(~np.isfinite(rho_surf) | (rho_surf <= 0)):
            raise ValueError("Surface air density must be finite and positive")
        if np.any(~np.isfinite(H) | ~np.isfinite(temp) | (temp <= 0.) | ~np.isfinite(ust)):
            raise ValueError("Surface turbulence drivers must be finite and temperature positive")
        # Inverse L is well behaved for neutral heat flux and strong instability.
        inv_L = -0.4 * 9.80665 * H / (ust**3 * temp * rho_surf * 1005.0)
        neutral = in_bl & (h * np.abs(inv_L) < 1.)
        stable = in_bl & ~neutral & (inv_L > 0.)
        unstable = in_bl & ~neutral & (inv_L < 0.)
        su, sv, sw, tu, tv, tw, grad = (np.zeros(n) for _ in range(7))
        # Freeze the profile below 1 cm AGL to regularize the surface singularity;
        # the derivative is zero there, consistent with this extension.
        zm = np.maximum(z, 0.01)
        if np.any(neutral):
            i = neutral
            corr = zm[i] / ust[i]
            su[i] = 0.01 + 2. * ust[i] * np.exp(-3e-4 * corr)
            raw = 1.3 * ust[i] * np.exp(-2e-4 * corr)
            sw[i] = sv[i] = raw + 0.01
            grad[i] = -2e-4 * raw / ust[i]
            tu[i] = tv[i] = tw[i] = 0.5 * zm[i] / sw[i] / (1. + 1.5e-3 * corr)
        if np.any(stable):
            i = stable
            eta = np.minimum(zm[i] / h[i], 1.)
            su[i] = 0.01 + 2. * ust[i] * (1. - eta)
            sw[i] = sv[i] = 0.01 + 1.3 * ust[i] * (1. - eta)
            grad[i] = -1.3 * ust[i] / h[i]
            tu[i] = 0.15 * h[i] / su[i] * np.sqrt(eta)
            tv[i] = 0.467 * tu[i]
            tw[i] = 0.1 * h[i] / sw[i] * eta**0.8
        if np.any(unstable):
            i = unstable
            eta = np.minimum(zm[i] / h[i], 1.)
            su[i] = sv[i] = 0.01 + ust[i] * np.cbrt(12. - 0.5 * h[i] * inv_L[i])
            wstar2 = np.cbrt(9.80665 * h[i] * H[i] / (temp[i] * rho_surf[i] * 1005.0))**2
            raw = np.sqrt(1.2 * wstar2 * (1. - 0.9 * eta) * eta**(2./3.)
                          + (1.8 - 1.4 * eta) * ust[i]**2)
            sw[i] = raw + 0.01
            grad[i] = (-1.4 * ust[i]**2 + wstar2 * (0.8 * eta**(-1./3.) - 1.8 * eta**(2./3.))) / (2. * raw * h[i])
            tu[i] = tv[i] = 0.15 * h[i] / su[i]
            abs_z_over_L = zm[i] * np.abs(inv_L[i])
            tw[i] = np.where(abs_z_over_L < 1.,
                             0.1 * zm[i] / (sw[i] * (0.55 - 0.38 * np.minimum(abs_z_over_L, 1.))),
                             np.where(eta < 0.1, 0.59 * zm[i] / sw[i],
                                      0.15 * h[i] / sw[i] * (-np.expm1(-5. * eta))))
        grad[in_bl & (z < 0.01)] = 0.
        tu[in_bl] = np.maximum(tu[in_bl], 10.)
        tv[in_bl] = np.maximum(tv[in_bl], 10.)
        tw[in_bl] = np.maximum(tw[in_bl], 30.)

    if np.any(~in_bl):
        # Without geographic coordinates Coriolis uses the sampled particle
        # latitude, which can change even within the same model column.
        if lat_coords is None or lon_coords is None:
            column_cache = None
        i = np.flatnonzero(~in_bl)
        u, v = as_grid(u_3d), as_grid(v_3d)
        ny, nx = u.shape[1:]
        # Work once per occupied column, independent of pressure or layer labels.
        locations, inverse = np.unique(y_idx[i] * nx + x_idx[i], return_inverse=True)
        yy, xx = locations // nx, locations % nx
        zz = heights[:, yy, xx].astype(float)
        if column_cache is not None:
            if not column_cache:
                column_cache['valid'] = np.zeros((ny, nx), dtype=bool)
                column_cache['sigma'] = np.empty(heights.shape, dtype=float)
            missing = ~column_cache['valid'][yy, xx]
        else:
            missing = np.ones(len(locations), dtype=bool)
        if np.any(missing):
            my, mx = yy[missing], xx[missing]
            if lat_coords is None or lon_coords is None:
                _, first = np.unique(inverse, return_index=True)
                column_lat = lat[i[first]][missing]
            else:
                column_lat = None
            calculated = _free_tropospheric_sigma_columns(
                u, v, heights, my, mx, norm_depth_m,
                lat_coords, lon_coords, x_coords, y_coords, column_lat)
            if column_cache is not None:
                column_cache['sigma'][:, my, mx] = calculated
                column_cache['valid'][my, mx] = True
            else:
                sigma_column = calculated
        if column_cache is not None:
            sigma_column = column_cache['sigma'][:, yy, xx]
        sw[i], grad[i] = _sample_column(sigma_column, zz, z[i], inverse)
        su[i] = sv[i] = 0.5
        tu[i] = tv[i] = 300.
        tw[i] = 100.
    return su**2, sv**2, sw**2, tu, tv, tw, grad


def _free_tropospheric_sigma_columns(u, v, heights, yy, xx, norm_depth_m,
                                    lat_coords, lon_coords, x_coords, y_coords,
                                    column_lat):
    """Height-dependent FT sigma for previously unvisited met columns."""
    ny, nx = u.shape[1:]
    zz, uc, vc = (a[:, yy, xx].astype(float) for a in (heights, u, v))
    xm, xp = np.maximum(xx - 1, 0), np.minimum(xx + 1, nx - 1)
    ym, yp = np.maximum(yy - 1, 0), np.minimum(yy + 1, ny - 1)
    if lat_coords is not None and lon_coords is not None:
        lats, lons = np.asarray(lat_coords), np.asarray(lon_coords)
        dx = 6371000. * np.cos(np.deg2rad(lats[yy])) * np.deg2rad(lons[xp] - lons[xm])
        dy = 6371000. * np.deg2rad(lats[yp] - lats[ym])
        f = 2. * 7.2921159e-5 * np.sin(np.deg2rad(lats[yy]))
    else:
        xc = np.arange(nx, dtype=float) if x_coords is None else np.asarray(x_coords)
        yc = np.arange(ny, dtype=float) if y_coords is None else np.asarray(y_coords)
        dx, dy = xc[xp] - xc[xm], yc[yp] - yc[ym]
        f = 2. * 7.2921159e-5 * np.sin(np.deg2rad(column_lat))
    def diff(a, b, distance):
        return np.divide(a - b, distance, out=np.zeros_like(a, dtype=float), where=np.abs(distance) > 1e-8)
    dudx = diff(u[:, yy, xp], u[:, yy, xm], dx)
    dudy = diff(u[:, yp, xx], u[:, ym, xx], dy)
    dvdx = diff(v[:, yy, xp], v[:, yy, xm], dx)
    dvdy = diff(v[:, yp, xx], v[:, ym, xx], dy)
    phi = np.sqrt(0.3 * (dvdx - dudy + f)**2 + (dudy + dvdx)**2 + (dudx - dvdy)**2)
    shear2 = _column_gradient(uc, zz)**2 + _column_gradient(vc, zz)**2
    dissipation = np.clip(phi * shear2 * norm_depth_m**2 / 24., 1e-6, 1.)
    return np.sqrt(100. * dissipation)


def calculate_mesoscale_turbulence(x_indices, y_indices, z_current,
                                   u_3d, v_3d, lev_indices,
                                   turbmeso=0.16, window_size=3,
                                   z_decay_m=None,
                                   min_sigma_m=0.0):
    """
    Return mesoscale component variances per particle (sigma^2, m^2/s^2).

    Args:
        x_indices, y_indices: nearest grid integer indices per particle (0-based)
        z_current: particle heights (m) or single scalar (broadcasted)
        u_3d, v_3d: xarray-like with .values [lev, y, x] and coords consistent with lev_indices
        lev_indices: integer level index per particle (same indexing as u_3d.values)
        turbmeso: fraction scaling (0..1)
        window_size: odd integer
        z_decay_m: optional vertical e-folding length (m). If None, no vertical decay.
        min_sigma_m: optional minimum sigma (m/s). If <=0, no floor.
        
    Returns:
        sigma2_u_meso: (n_particles,) u-component variance in m^2/s^2
        sigma2_v_meso: (n_particles,) v-component variance in m^2/s^2
        sigma2_w_meso: (n_particles,) w-component variance in m^2/s^2
    """
    assert window_size % 2 == 1, "window_size must be odd"
    n_particles = len(x_indices)
    sigma2_u_meso = np.zeros(n_particles, dtype=float)
    sigma2_v_meso = np.zeros(n_particles, dtype=float)

    # Ensure arrays
    x_idx = np.asarray(x_indices, dtype=int)
    y_idx = np.asarray(y_indices, dtype=int)
    lev_idx = np.asarray(lev_indices, dtype=int)
    if lev_idx.size != n_particles:
        raise ValueError("lev_indices must have same length as x_indices/y_indices")
    lev_idx_unique = np.unique(lev_idx)

    def box_mean(arr, k):
        pad = k // 2
        arr_p = np.pad(arr, ((pad, pad), (pad, pad)), mode='edge')
        cs = np.pad(arr_p, ((1, 0), (1, 0)), mode='constant').cumsum(axis=0).cumsum(axis=1)
        S = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
        return S / (k*k)

    for lev in lev_idx_unique:
        u_vals = np.asarray(u_3d.values if hasattr(u_3d, 'values') else u_3d)
        v_vals = np.asarray(v_3d.values if hasattr(v_3d, 'values') else v_3d)
        u2d = np.asarray(u_vals[lev])
        v2d = np.asarray(v_vals[lev])

        u_mean = box_mean(u2d, window_size)
        v_mean = box_mean(v2d, window_size)

        u_var = np.maximum(box_mean(u2d*u2d, window_size) - u_mean*u_mean, 0.0)
        v_var = np.maximum(box_mean(v2d*v2d, window_size) - v_mean*v_mean, 0.0)

        mask = (lev_idx == lev)
        if not np.any(mask):
            continue

        ys = np.clip(y_idx[mask], 0, u_var.shape[0]-1)
        xs = np.clip(x_idx[mask], 0, u_var.shape[1]-1)
        sigma2_u_meso[mask] = u_var[ys, xs]
        sigma2_v_meso[mask] = v_var[ys, xs]

    # Apply tuning scale.
    sigma2_u_meso *= (turbmeso**2)
    sigma2_v_meso *= (turbmeso**2)

    # Optional vertical decay
    if z_decay_m is not None:
        if float(z_decay_m) <= 0.0:
            raise ValueError("z_decay_m must be > 0 when provided")
        z_arr = np.asarray(z_current)
        if z_arr.size == 1:
            z_arr = np.full(n_particles, float(z_arr))
        elif z_arr.size != n_particles:
            raise ValueError("z_current must be scalar or length n_particles")
        decay = np.exp(-z_arr / float(z_decay_m))
        sigma2_u_meso *= decay
        sigma2_v_meso *= decay

    # Optional floor: min sigma (std) -> convert to variance
    if float(min_sigma_m) > 0.0:
        min_var = (float(min_sigma_m))**2
        sigma2_u_meso = np.maximum(sigma2_u_meso, min_var)
        sigma2_v_meso = np.maximum(sigma2_v_meso, min_var)

    sigma2_w_meso = 0.25 * (sigma2_u_meso + sigma2_v_meso)

    return sigma2_u_meso, sigma2_v_meso, sigma2_w_meso


def calculate_drift_correction_hanna(
    x_indices, y_indices, lev_indices,
    height_vals, rho_vals,
    u_3d, 
    sigma2_w, dsigwdz, in_bl, w_turb,
    eps=np.float32(1e-8)
):
    """
    Thomson well-mixed drift correction for the vertical turbulent velocity.

    The returned correction is
        0.5 * (1 + w'^2/sigma_w^2) * d(sigma_w^2)/dz
        + sigma_w^2 / rho * d(rho)/dz.

    ``w_turb`` uses the sign convention of the backward model's vertical
    displacement (the correction therefore has the same sign as the forward
    Thomson correction). ``dsigwdz`` is d(sigma_w)/dz.

    Returns: drift per particle (N,), float32
    """
    x_indices = np.asarray(x_indices, dtype=np.int32)
    y_indices = np.asarray(y_indices, dtype=np.int32)
    k         = np.asarray(lev_indices, dtype=np.int32)
    sigma2_w  = np.asarray(sigma2_w, dtype=np.float32)
    dsigwdz   = np.asarray(dsigwdz,  dtype=np.float32)
    in_bl     = np.asarray(in_bl,    dtype=bool)
    w_turb    = np.asarray(w_turb,   dtype=np.float32)

    u_vals     = as_grid(u_3d)
    L_lev, Ny, Nx = u_vals.shape
    height_arr = as_grid(height_vals)
    rho_arr    = as_grid(rho_vals)

    k_m = np.maximum(k - 1, 0)
    k_p = np.minimum(k + 1, L_lev - 1)
    # Both BL and FT use the same analytic sigma and density correction.
    rho_k = rho_arr[k, y_indices, x_indices]
    dz = height_arr[k_p, y_indices, x_indices] - height_arr[k_m, y_indices, x_indices]
    dz = np.where(np.abs(dz) < eps, np.sign(dz) * eps + (dz == 0) * eps, dz)
    drho_dz = (rho_arr[k_p, y_indices, x_indices] - rho_arr[k_m, y_indices, x_indices]) / dz
    sigma2 = np.maximum(sigma2_w, eps)
    velocity_factor = 1.0 + w_turb**2 / sigma2
    drift = (velocity_factor * np.sqrt(sigma2) * dsigwdz
             + sigma2 * drho_dz / np.maximum(rho_k, eps)).astype(np.float32)

    return drift

