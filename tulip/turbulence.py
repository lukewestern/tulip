"""Turbulence parameterization schemes for atmospheric transport."""

import numpy as np


def calculate_turbulence_at_particles(
    x_indices, y_indices, z_particles, p_particles, pblh_at_particles,
    u_3d, v_3d, height_3d, rho_vals,
    T_surface, heatflux_particles, latitude, ustar_at_particles,
    surface_roughness_particles,
    lev_coords=None,
    x_coords=None,
    y_coords=None,
    scheme='hanna',
    norm_depth_m=500.0,
):
    """
    Compute boundary layer and free troposphere turbulence parameters for particles.
    Unless running with fixed values (scheme='default'), which is very much not recommended,
    this function uses the Hanna (1982) parameterization for particles in theboundary layer 
    for particles (as given in the FLEXPART v6.2 documentation) and the formulation
    of Brown (1973) as explained in Mirza et al. (2020) for free troposphere particles.
    
    Returns:
        sigma2_u_particles, sigma2_v_particles, sigma2_w_particles,
        tau_L_u_particles, tau_L_v_particles, tau_L_w_particles
        
    Notes / assumptions:
      - heatflux_particles: sensible heat flux H (W/m2), upward positive.
      - rho_vals: 3D array (lev,y,x) or (z,y,x). We use level 0 for surface rho if available.
      - T_surface: 2-m or surface T in K. If q_surface given (kg/kg), theta_v computed; else
        theta_v ~= T_surface assumed (reasonable in many cases but not ideal).
      - pblh_at_particles: mixing-layer height (m). If <=0 or NaN, particles considered FT.
    - u_3d, v_3d, height_3d can be arrays or xarray-like objects.
    """
    # --- safety & constants ---
    eps = 1e-8
    kappa = 0.40
    g = 9.80665
    cp = 1005.0
    omega_rot = 7.2921159e-5  # rad/s

    # Prevent unrealistic PBLH
    pblh_at_particles  = np.maximum(pblh_at_particles, 200.0)

    # cast to arrays
    x_idx = np.asarray(x_indices, dtype=int)
    y_idx = np.asarray(y_indices, dtype=int)
    z = np.asarray(z_particles, dtype=float)
    p_part = np.asarray(p_particles, dtype=float)
    pblh = np.asarray(pblh_at_particles, dtype=float)
    H = np.asarray(heatflux_particles, dtype=float)
    ustar = np.asarray(ustar_at_particles, dtype=float)
    z0 = np.asarray(surface_roughness_particles, dtype=float)

    n = z.size
    # output arrays (std dev, not variance; will square at return)
    sigma_u = np.zeros(n, dtype=float)
    sigma_v = np.zeros(n, dtype=float)
    sigma_w = np.zeros(n, dtype=float)
    tau_u = np.zeros(n, dtype=float)
    tau_v = np.zeros(n, dtype=float)
    tau_w = np.zeros(n, dtype=float)

    # quick default scheme
    if scheme == 'default':
        sigma_u[:] = 1.5
        sigma_v[:] = 1.5
        sigma_w[:] = 0.5
        tau_u[:] = 300.0
        tau_v[:] = 300.0
        tau_w[:] = 300.0
        return (sigma_u**2).astype(np.float32), (sigma_v**2).astype(np.float32), (sigma_w**2).astype(np.float32), \
               tau_u.astype(np.float32), tau_v.astype(np.float32), tau_w.astype(np.float32)

    # --- surface rho and theta_v ---
    # Attempt to fetch surface rho from rho_vals if shaped (lev,y,x), else assume rho_vals already surface-per-particle
    rho_vals_arr = np.asarray(rho_vals)
    if rho_vals_arr.ndim == 3:
        # assume indexing [lev=0, y, x]
        rho_surf = rho_vals_arr[0, y_idx, x_idx].astype(float)
    elif rho_vals_arr.ndim == 2 and rho_vals_arr.shape[0] == n:
        rho_surf = rho_vals_arr[:, y_idx[0], x_idx[0]] if rho_vals_arr.shape[1] != n else rho_vals_arr
        # fallback: try elementwise if shapes confusing
        rho_surf = np.asarray(rho_vals_arr).reshape(-1)[:n]
    else:
        # if already per-particle
        rho_surf = np.asarray(rho_vals_arr, dtype=float)
        if rho_surf.size != n:
            rho_surf = np.full(n, np.mean(rho_surf))

    # --- Obukhov length (robust) ---
    # Protect very small H (neutral): set L to large magnitude (neutral) when |H| small
    H_safe = np.where(np.abs(H) < 1e-6, np.nan, H)
    # L = - (u_*^3 * theta_v * rho * cp) / (kappa * g * H)
    # Assume theta_v ~ T_surface (valid in well-mixed PBL)
    L = - (ustar**3 * T_surface * rho_surf * cp) / (kappa * g * H_safe)
    # mark neutral where H ~ 0
    neutral_flag = np.isnan(L) | (np.abs(L) <= 1.0)  # threshold +-1 as your prior code used
    stable_flag  = ~neutral_flag & (L > 1.0)
    unstable_flag= ~neutral_flag & (L < -1.0)

    # particles inside / above boundary layer
    in_bl = z <= pblh
    above_bl = ~in_bl | ~(pblh > 0)

    # --- Coriolis f per particle ---
    lat = np.asarray(latitude)
    if lat.size == 1:
        f_all = np.full(n, 2.0 * omega_rot * np.sin(np.deg2rad(float(lat))))
    else:
        f_all = 2.0 * omega_rot * np.sin(np.deg2rad(lat))
        if f_all.size != n:
            # fallback: use scalar mean
            f_all = np.full(n, np.mean(f_all))
    f_all = np.maximum(np.abs(f_all), 1e-6)

    # --- BOUNDARY LAYER (Hanna-like / FLEXPART-inspired) ---
    # Apply Hanna (1982) equations only to boundary layer particles
    # Also use the adjusted parameters from FLEXPART v6.2 (https://folk.nilu.no/~andreas/flexpart/flexpart62.pdf)
    # Masks inside BL and stable/neutral/unstable subsets
    mask_stable = in_bl & stable_flag
    mask_neutral = in_bl & neutral_flag
    mask_unstable = in_bl & unstable_flag

    # Stable
    if np.any(mask_stable):
        idx = np.where(mask_stable)[0]
        z_m = z[idx]
        h_m = pblh[idx]
        ustar_m = np.maximum(ustar[idx], 1e-3)
        # horizontal std devs (empirical)
        sigma_u[idx] = 2.0 * ustar_m * (1.0 - z_m / h_m)
        sigma_v[idx] = 1.3 * ustar_m * (1.0 - z_m / h_m)
        sigma_w[idx] = sigma_v[idx].copy()
        mult = np.sqrt(h_m * z_m)
        tau_u[idx] = 0.15 * mult / np.maximum(sigma_u[idx], 1e-3)
        tau_v[idx] = 0.07 * mult / np.maximum(sigma_v[idx], 1e-3)
        tau_w[idx] = 0.10 * mult / np.maximum(sigma_w[idx], 1e-3)

    # Neutral
    if np.any(mask_neutral):
        idx = np.where(mask_neutral)[0]
        z_m = z[idx]
        ustar_m = np.maximum(ustar[idx], 1e-3)
        f_m = f_all[idx]
        # decaying factor with rotation (empirical)
        exp_u = np.exp(-3.0 * f_m * z_m / ustar_m)
        exp_v = np.exp(-2.0 * f_m * z_m / ustar_m)
        sigma_u[idx] = 2.0 * ustar_m * exp_u
        sigma_v[idx] = 1.3 * ustar_m * exp_v
        sigma_w[idx] = sigma_v[idx].copy()
        # timescales: use typical neutral scaling (pblh fallback if available)
        h_m = np.maximum(pblh[idx], np.maximum(z_m*2.0, 1.0))  # avoid zero pblh
        tau_u[idx] = 0.5 * h_m / np.maximum(sigma_u[idx], 1e-3) / (1.0 + 15.0 * h_m * f_m / ustar_m)
        tau_v[idx] = tau_u[idx].copy()
        tau_w[idx] = tau_u[idx].copy()

    # Unstable
    if np.any(mask_unstable):
        idx = np.where(mask_unstable)[0]
        h_m = pblh[idx]
        ustar_m = np.maximum(ustar[idx], 1e-3)
        absL = np.maximum(np.abs(L[idx]), 1e-6)
        h_over_absL = np.minimum(h_m / absL, 20.0)
        # empirical horizontal sigma (kept as in your code)
        sigma_u[idx] = ustar_m * (12.0 + h_over_absL / 2.0)**(1.0/3.0)
        sigma_v[idx] = sigma_u[idx].copy()
        # convective velocity scale w_*
        # ensure H and rho are valid for these indices
        H_idx = H[idx]
        rho_idx = rho_surf[idx]
        # protect sign: w_star uses upward positive H; negative H -> set small w*
        w_star = np.where(H_idx > 0,
                          (g * h_m * H_idx / (T_surface[idx] * rho_idx * cp + eps))**(1.0/3.0),
                          1e-3)
        z_over_h = np.maximum(z[idx] / h_m, 1e-6)
        # empirical vertical sigma
        sigma_w[idx] = w_star * np.sqrt(np.maximum(0.0, 1.2*(1.0 - 0.9 * z_over_h) * z_over_h**(2.0/3.0) + \
                                                   (1.8 - 1.4*z_over_h) * ustar_m))
        # tau horizontal ~ 0.15*h/sigma_u
        tau_u[idx] = 0.15 * h_m / np.maximum(sigma_u[idx], 1e-3)
        tau_v[idx] = tau_u[idx].copy()
        # tau_w: piecewise rules (cleaned up)
        # near-surface small z/h:
        z_m = z[idx]
        z0_m = z0[idx]
        L_m = L[idx]
        z_minus_z0 = z_m - z0_m  # This is z - z0, as in the formula

        # Near-surface layer (z/h < 0.1)
        near_surface = z_over_h < 0.1

        # Split into two conditions based on z - z0 > -L
        condition_met = near_surface & (z_minus_z0 > -L_m)  # Use special formula
        condition_not_met = near_surface & (z_minus_z0 <= -L_m)  # Use simple formula

        # Special near-surface formula: z - z0 > -L
        if np.any(condition_met):
            idx_special = idx[condition_met]
            z_special = z_m[condition_met]
            z0_special = z0_m[condition_met]
            L_special = L_m[condition_met]
            z_minus_z0_special = z_special - z0_special
            sigma_w_special = sigma_w[idx_special]
            
            # Protect from division by zero
            L_safe = np.where(np.abs(L_special) < eps, np.sign(L_special)*eps + (L_special==0)*eps, L_special)
            denom_factor = 0.55 - 0.38 * z_minus_z0_special / L_safe
            denom_factor = np.maximum(denom_factor, 0.1)  # Avoid negative/zero denominators
            
            tau_w[idx_special] = 0.1 * z_special / (np.maximum(sigma_w_special, 1e-3) * denom_factor)

        # Simple formula for near-surface when condition not met
        if np.any(condition_not_met):
            idx_simple = idx[condition_not_met]
            tau_w[idx_simple] = 0.59 * z_m[condition_not_met] / np.maximum(sigma_w[idx_simple], 1e-3)

        # Mid-layer (z/h >= 0.1)
        mid_mask = z_over_h >= 0.1
        if np.any(mid_mask):
            idx_mid = idx[mid_mask]
            tau_w[idx_mid] = 0.15 * z_m[mid_mask] / np.maximum(sigma_w[idx_mid], 1e-3) * \
                            (1.0 - np.exp(-5.0 * z_over_h[mid_mask]))

    # --- FREE TROPOSPHERE ---
    # Use Brown 1973 formulation, explained in Mirza et al., https://doi.org/10.1002/qj.4681
    if np.any(above_bl):
        idx_ft = np.where(above_bl)[0]

        # horizontal defaults (NAME-like)
        sigma_u[idx_ft] = 0.5
        sigma_v[idx_ft] = 0.5
        tau_u[idx_ft] = 300.0
        tau_v[idx_ft] = 300.0
        tau_w[idx_ft] = 100.0

        # shear-based vertical variance proxy (physically consistent units: m/s)
        # Extract arrays from xarray-like objects
        u_arr = np.asarray(u_3d.values if hasattr(u_3d, 'values') else u_3d)
        v_arr = np.asarray(v_3d.values if hasattr(v_3d, 'values') else v_3d)
        z_arr = np.asarray(height_3d.values if hasattr(height_3d, 'values') else height_3d)

        if lev_coords is None:
            if hasattr(u_3d, 'coords') and 'lev' in u_3d.coords:
                lev_coords_arr = np.asarray(u_3d.coords['lev'].values)
            else:
                lev_coords_arr = np.arange(u_arr.shape[0], dtype=float)
        else:
            lev_coords_arr = np.asarray(lev_coords)

        if x_coords is None:
            if hasattr(u_3d, 'coords') and 'x' in u_3d.coords:
                x_coords_arr = np.asarray(u_3d.coords['x'].values)
            else:
                x_coords_arr = np.arange(u_arr.shape[2], dtype=float)
        else:
            x_coords_arr = np.asarray(x_coords)

        if y_coords is None:
            if hasattr(u_3d, 'coords') and 'y' in u_3d.coords:
                y_coords_arr = np.asarray(u_3d.coords['y'].values)
            else:
                y_coords_arr = np.arange(u_arr.shape[1], dtype=float)
        else:
            y_coords_arr = np.asarray(y_coords)

        # build masked arrays per ft particle
        # Ensure p_part units correspond to lev_coords; find nearest level per FT particle
        p_mask = p_part[idx_ft]
        # find nearest lev index for each particle (handle shapes carefully)
        # produce (nlev, n_ft) diff and argmin along axis=0
        diffs = np.abs(lev_coords_arr[:, None] - p_mask[None, :])
        lev_inds_rel = np.argmin(diffs, axis=0)
        lev_inds = np.clip(lev_inds_rel, 1, u_arr.shape[0]-2)

        # safe xy indices
        x_safe = np.clip(x_idx[idx_ft], 1, u_arr.shape[2]-2)
        y_safe = np.clip(y_idx[idx_ft], 1, u_arr.shape[1]-2)

        # compute finite-difference horizontal derivatives at the particle level
        dx = np.maximum(2.0 * (x_coords_arr[1] - x_coords_arr[0]), 1e-6)
        dy = np.maximum(2.0 * (y_coords_arr[1] - y_coords_arr[0]), 1e-6)
        dudx = (u_arr[lev_inds, y_safe, x_safe+1] - u_arr[lev_inds, y_safe, x_safe-1]) / dx
        dudy = (u_arr[lev_inds, y_safe+1, x_safe] - u_arr[lev_inds, y_safe-1, x_safe]) / dy
        dvdx = (v_arr[lev_inds, y_safe, x_safe+1] - v_arr[lev_inds, y_safe, x_safe-1]) / dx
        dvdy = (v_arr[lev_inds, y_safe+1, x_safe] - v_arr[lev_inds, y_safe-1, x_safe]) / dy

        # vorticity/stretch metrics
        flat_local = np.maximum(np.abs(2.0 * omega_rot * np.sin(np.deg2rad(latitude[idx_ft]))), 1e-6)
        zeta_a = dvdx - dudy + flat_local
        D_shear = dudy + dvdx
        D_stretch = dudx - dvdy
        Phi = np.maximum(np.sqrt(0.3 * zeta_a**2 + D_shear**2 + D_stretch**2), 1e-8)

        # vertical shear: two-level difference around lev_inds
        km = lev_inds - 1
        kp = lev_inds + 1
        speed_km = np.sqrt(u_arr[km, y_safe, x_safe]**2 + v_arr[km, y_safe, x_safe]**2)
        speed_kp = np.sqrt(u_arr[kp, y_safe, x_safe]**2 + v_arr[kp, y_safe, x_safe]**2)
        delta_V = np.abs(speed_kp - speed_km)
        dz = np.maximum(np.abs(z_arr[kp, y_safe, x_safe] - z_arr[km, y_safe, x_safe]), 1e-3)
        # normalize to typical depth scale
        delta_V_norm = delta_V * (norm_depth_m / dz)

        epsilon = np.clip((Phi * delta_V_norm**2) / 24.0, 1e-6, 1.0)
        sigma_w[idx_ft] = np.sqrt(epsilon * tau_w[idx_ft])
   

    # --- final clipping and consistency ---
    # reasonable bounds (std dev: m/s)
    sigma_u = np.clip(sigma_u, 1e-3, 50.0)
    sigma_v = np.clip(sigma_v, 1e-3, 50.0)
    sigma_w = np.clip(sigma_w, 1e-4, 20.0)

    # Ensure minimum sigma_w in upper PBL does not go too small
    sigma_w = np.where((z/pblh) > 0.8, np.maximum(sigma_w, 0.3), sigma_w)

    # timescale bounds (s)
    tau_u = np.clip(tau_u, 1.0, 72000.0)
    tau_v = np.clip(tau_v, 1.0, 72000.0)
    tau_w = np.clip(tau_w, 1.0, 72000.0)

    # return variances (σ²) to match your earlier API + timescales
    return (sigma_u**2).astype(np.float32), (sigma_v**2).astype(np.float32), (sigma_w**2).astype(np.float32), \
           tau_u.astype(np.float32), tau_v.astype(np.float32), tau_w.astype(np.float32)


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
    height_vals, press_vals, rho_vals,
    u_3d, v_3d, pblh_xy,
    lat_location,
    ustar_xy,
    H_xy, T_surface_xy,  
    x_coords=None,
    y_coords=None,
    tau_L_w_ft=np.float32(100.0),
    norm_depth_m=np.float32(500.0),
    eps=np.float32(1e-8)
):
    """
    Drift correction with analytic BL derivatives (Hanna scheme) and FT finite-difference.
    
    Uses:
    - Analytic ∂σw²/∂z for BL (stable, neutral, unstable)
    - Finite-difference with shear proxy for FT
    - Sparse k±1 deduplication
    
    Returns: drift per particle (N,)
    """
    kappa = 0.4
    cp = 1005.0
    g = 9.80665
    # Shapes and arrays
    u_vals = u_3d.values if hasattr(u_3d, 'values') else u_3d
    v_vals = v_3d.values if hasattr(v_3d, 'values') else v_3d
    L, Ny, Nx = u_vals.shape
    
    # Grid metrics
    if x_coords is None:
        if hasattr(u_3d, 'coords') and 'x' in u_3d.coords:
            x_coords_arr = np.asarray(u_3d.coords['x'].values)
        else:
            x_coords_arr = np.arange(Nx, dtype=float)
    else:
        x_coords_arr = np.asarray(x_coords)

    if y_coords is None:
        if hasattr(u_3d, 'coords') and 'y' in u_3d.coords:
            y_coords_arr = np.asarray(u_3d.coords['y'].values)
        else:
            y_coords_arr = np.arange(Ny, dtype=float)
    else:
        y_coords_arr = np.asarray(y_coords)

    dx = float(x_coords_arr[1] - x_coords_arr[0]) if x_coords_arr.size > 1 else 1.0
    dy = float(y_coords_arr[1] - y_coords_arr[0]) if y_coords_arr.size > 1 else 1.0
    
    # Neighbor levels per particle
    k = lev_indices
    k_m = np.maximum(k - 1, 0)
    k_p = np.minimum(k + 1, L - 1)
    
    # Triplets for km/kp and deduplicate
    trip = np.stack([
        np.concatenate([x_indices, x_indices]).astype(np.int32),
        np.concatenate([y_indices, y_indices]).astype(np.int32),
        np.concatenate([k_m,        k_p       ]).astype(np.int32),
    ], axis=1)
    uniq, inv = np.unique(trip, axis=0, return_inverse=True)
    xu, yu, ku = uniq[:,0], uniq[:,1], uniq[:,2]
    
    # Safe XY for gradients
    xsu = np.clip(xu, 1, Nx-2)
    ysu = np.clip(yu, 1, Ny-2)
    
    # Level heights and fields at unique columns
    z_u = height_vals[ku, yu, xu].astype(np.float32)
    pblh_u = np.asarray(pblh_xy.values if hasattr(pblh_xy, 'values') else pblh_xy)[yu, xu].astype(np.float32)
    ustar_u = np.asarray(ustar_xy.values if hasattr(ustar_xy, 'values') else ustar_xy)[yu, xu].astype(np.float32)
    T_surf_u = np.asarray(T_surface_xy.values if hasattr(T_surface_xy, 'values') else T_surface_xy)[yu, xu].astype(np.float32)
    rho_surf_u = rho_vals[0, yu, xu].astype(np.float32)
    H_u = np.asarray(H_xy.values if hasattr(H_xy, 'values') else H_xy)[yu, xu].astype(np.float32)
    obukhov_length = - (ustar_u**3 * T_surf_u * rho_surf_u * cp) / (kappa * g * H_u)
            
    # Latitude per unique column
    if np.ndim(lat_location) == 0:
        lat_u = np.full_like(xu, float(lat_location), dtype=np.float32)
    else:
        lat_u = lat_location[yu, xu].astype(np.float32)
    
    # Coriolis parameter
    omega_rot = np.float32(7.2921159e-5)
    f_u = np.maximum(np.abs(2.0 * omega_rot * np.sin(np.deg2rad(lat_u))), 1e-6).astype(np.float32)
    
    # Decide BL vs FT at each unique triplet level
    in_bl_u = z_u <= pblh_u
    
    # Allocate output for sigma2 at unique triplets
    sigma2_u = np.empty_like(z_u, dtype=np.float32)
    
    # --- BL: Analytic approach ---
    if np.any(in_bl_u):
        # Compute σw² at k±1 using Hanna formulas
        h_u_bl = pblh_u[in_bl_u]
        us_u_bl = ustar_u[in_bl_u]
        L_u_bl = obukhov_length[in_bl_u]
        f_u_bl = f_u[in_bl_u]
        z_u_bl = z_u[in_bl_u]
        
        # Classify stability
        h_over_L = h_u_bl / np.where(np.abs(L_u_bl) < eps, np.sign(L_u_bl)*eps + (L_u_bl==0)*eps, L_u_bl)
        stable = h_over_L >= 1.0
        neutral = (h_over_L > -1.0) & (h_over_L < 1.0)
        unstable = h_over_L <= -1.0
        
        sigma_w_bl = np.zeros_like(z_u_bl)
        
        # Stable
        if np.any(stable):
            idx_s = stable
            sigma_w_bl[idx_s] = 1.3 * us_u_bl[idx_s] * np.maximum(1.0 - z_u_bl[idx_s]/h_u_bl[idx_s], 0.0)
        
        # Neutral
        if np.any(neutral):
            idx_n = neutral
            sigma_w_bl[idx_n] = 1.3 * us_u_bl[idx_n] * np.exp(-2.0 * f_u_bl[idx_n] * z_u_bl[idx_n] / np.maximum(us_u_bl[idx_n], eps))
        
        # Unstable
        if np.any(unstable):
            idx_uns = unstable
            if H_u is not None and T_surf_u is not None and rho_surf_u is not None:
                h_uns = h_u_bl[idx_uns]
                us_uns = us_u_bl[idx_uns]
                H_uns = H_u[in_bl_u][idx_uns]
                T_uns = T_surf_u[in_bl_u][idx_uns]
                rho_uns = rho_surf_u[in_bl_u][idx_uns]
                
                g = 9.80665
                cp = 1005.0
                w_star = np.where(
                    H_uns > 0,
                    (g * h_uns * H_uns / (T_uns * rho_uns * cp + eps))**(1.0/3.0),
                    eps
                )
                z_over_h = np.maximum(z_u_bl[idx_uns] / h_uns, eps)
                A = 1.2 * (1.0 - 0.9 * z_over_h)
                B = 1.8 - 1.4 * z_over_h
                inner = np.maximum(A * z_over_h**(2.0/3.0) + B * us_uns, eps)
                sigma_w_bl[idx_uns] = w_star * np.sqrt(inner)
            else:
                # Fallback to neutral
                sigma_w_bl[idx_uns] = 1.3 * us_u_bl[idx_uns] * np.exp(-2.0 * f_u_bl[idx_uns] * z_u_bl[idx_uns] / np.maximum(us_u_bl[idx_uns], eps))
        
        sigma2_u[in_bl_u] = np.clip(sigma_w_bl**2, 0.01, 4.0).astype(np.float32)
    
    # --- FT: Shear proxy (same as before) ---
    if np.any(~in_bl_u):
        # Use existing shear-based proxy
        idx_ft = ~in_bl_u
        ku_ft = ku[idx_ft]
        xsu_ft = xsu[idx_ft]
        ysu_ft = ysu[idx_ft]
        lat_ft = lat_u[idx_ft]
        
        # Horizontal gradients
        dudx = (u_vals[ku_ft, ysu_ft, xsu_ft+1] - u_vals[ku_ft, ysu_ft, xsu_ft-1]) / (2.0*dx)
        dudy = (u_vals[ku_ft, ysu_ft+1, xsu_ft] - u_vals[ku_ft, ysu_ft-1, xsu_ft]) / (2.0*dy)
        dvdx = (v_vals[ku_ft, ysu_ft, xsu_ft+1] - v_vals[ku_ft, ysu_ft, xsu_ft-1]) / (2.0*dx)
        dvdy = (v_vals[ku_ft, ysu_ft+1, xsu_ft] - v_vals[ku_ft, ysu_ft-1, xsu_ft]) / (2.0*dy)
        
        f_ft = np.maximum(np.abs(2.0 * omega_rot * np.sin(np.deg2rad(lat_ft))), 1e-5)
        zeta_a = dvdx - dudy + f_ft
        D_shear = dudy + dvdx
        D_stretch = dudx - dvdy
        Phi = np.maximum(np.sqrt(0.3 * zeta_a**2 + D_shear**2 + D_stretch**2), 1e-6)
        
        # Vertical shear
        km_ft = np.maximum(ku_ft - 1, 0)
        kp_ft = np.minimum(ku_ft + 1, L - 1)
        speed_km = np.sqrt(u_vals[km_ft, ysu_ft, xsu_ft]**2 + v_vals[km_ft, ysu_ft, xsu_ft]**2)
        speed_kp = np.sqrt(u_vals[kp_ft, ysu_ft, xsu_ft]**2 + v_vals[kp_ft, ysu_ft, xsu_ft]**2)
        delta_V = np.abs(speed_kp - speed_km)
        dz_ft = height_vals[kp_ft, ysu_ft, xsu_ft] - height_vals[km_ft, ysu_ft, xsu_ft]
        dz_ft = np.maximum(np.abs(dz_ft), 1e-3)
        delta_V_norm = delta_V * (norm_depth_m / dz_ft)
        
        epsilon = np.clip((Phi * delta_V_norm**2) / 24.0, 1e-6, 1.0)
        sigma2_u[idx_ft] = np.clip(epsilon * tau_L_w_ft, 0.01, 1.0).astype(np.float32)
    
    # --- Map back to particles and compute drift ---
    n = x_indices.shape[0]
    inv_m = inv[:n]
    inv_p = inv[n:]
    
    sigma2_km = sigma2_u[inv_m]
    sigma2_kp = sigma2_u[inv_p]
    
    z_km = height_vals[k_m, y_indices, x_indices]
    z_kp = height_vals[k_p, y_indices, x_indices]
    
    # Finite difference of (rho * sigma2)
    num = (rho_vals[k_p, y_indices, x_indices] * sigma2_kp) - (rho_vals[k_m, y_indices, x_indices] * sigma2_km)
    den = z_kp - z_km
    den = np.where(np.abs(den) < eps, np.sign(den) * eps + (den == 0) * eps, den)
    d_rho_sigma2_dz = num / den
    
    rho_k = rho_vals[k, y_indices, x_indices]
    drift = d_rho_sigma2_dz / np.maximum(rho_k, eps)
    
    return drift.astype(np.float32)
