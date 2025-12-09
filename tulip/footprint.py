"""Footprint calculation and grid management for atmospheric transport."""

import numpy as np
import pandas as pd
import xarray as xr

from .meteorology import UltraFastMetDataCache
from .turbulence import (
    calculate_turbulence_at_particles_fast,
    calculate_mesoscale_turbulence,
    calculate_drift_correction_hanna
)
from .transport import (
    pbl_boundary_interaction,
    vertical_boundary_reflection
)
from .utils import (
    degrees_to_meters,
    meters_to_degrees,
    create_spatial_lookup_cache,
    get_bilinear_indices_and_weights,
    bilinear_interpolate_2d,
    bilinear_interpolate_3d,
    interpolate_vertical_log_linear
)


class FootprintGrid:
    """Efficient spatial grid for accumulating particle residence times"""
    
    def __init__(self, lat_bounds, lon_bounds, resolution_x=0.05, resolution_y=0.05):
        """
        Args:
            lat_bounds: (min_lat, max_lat) in degrees
            lon_bounds: (min_lon, max_lon) in degrees  
            resolution_x: longitude resolution in degrees (default 0.05° ≈ 5.5 km)
            resolution_y: latitude resolution in degrees (default 0.05° ≈ 5.5 km)
        """
        self.lat_min, self.lat_max = lat_bounds
        self.lon_min, self.lon_max = lon_bounds
        self.resolution_x = resolution_x
        self.resolution_y = resolution_y
        
        # Create grid arrays with potentially different x/y resolution
        self.lat_edges = np.arange(self.lat_min, self.lat_max + self.resolution_y, self.resolution_y)
        self.lon_edges = np.arange(self.lon_min, self.lon_max + self.resolution_x, self.resolution_x)
        self.lat_centers = (self.lat_edges[:-1] + self.lat_edges[1:]) / 2
        self.lon_centers = (self.lon_edges[:-1] + self.lon_edges[1:]) / 2
        
        # Initialize footprint grid
        self.footprint = np.zeros((len(self.lat_centers), len(self.lon_centers)))
        
        
    def add_particles(self, lats, lons, weights=None):
        """Add particle positions to footprint with optional weighting"""
        if weights is None:
            weights = np.ones(len(lats))
            
        # Efficient grid index calculation (avoids np.digitize for performance)
        lat_indices = ((lats - self.lat_min) / self.resolution_y).astype(np.int32)
        lon_indices = ((lons - self.lon_min) / self.resolution_x).astype(np.int32)
        
        # Clip to valid ranges
        valid = (lat_indices >= 0) & (lat_indices < len(self.lat_centers)) & \
        (lon_indices >= 0) & (lon_indices < len(self.lon_centers))
        lat_indices = lat_indices[valid]
        lon_indices = lon_indices[valid]
        weights = weights[valid]
        
        # Accumulate weights into grid
        np.add.at(self.footprint, (lat_indices, lon_indices), weights)


def create_footprint_dataset(footprint_grid, release_time):
    """
    Convert FootprintGrid to xarray Dataset with time dimension

    Args:
        footprint_grid: FootprintGrid instance
        release_time: Release time (str or np.datetime64)

    Returns:
        xr.Dataset with dimensions (time, latitude, longitude)
    """
    # Convert time to datetime64 if string
    if isinstance(release_time, str):
        release_time = np.datetime64(release_time)

    # Create dataset with coordinates
    ds = xr.Dataset(
        data_vars={
            'footprint': (('time', 'latitude', 'longitude'), 
                         footprint_grid.footprint[np.newaxis, :, :]),
        },
        coords={
            'time': [release_time],
            'latitude': ('latitude', footprint_grid.lat_centers),
            'longitude': ('longitude', footprint_grid.lon_centers),
            'lat_bounds': ('latitude_bounds', footprint_grid.lat_edges),
            'lon_bounds': ('longitude_bounds', footprint_grid.lon_edges),
        },
        attrs={
            'resolution_x': footprint_grid.resolution_x,
            'resolution_y': footprint_grid.resolution_y,
            'units': 's',
            'long_name': 'Surface Influence Footprint',
            'description': 'Particle residence time per grid cell (height-weighted)',
        }
    )

    # Add coordinate attributes
    ds.latitude.attrs = {
        'units': 'degrees_north',
        'long_name': 'Latitude',
        'standard_name': 'latitude',
        'axis': 'Y'
    }

    ds.longitude.attrs = {
        'units': 'degrees_east',
        'long_name': 'Longitude',
        'standard_name': 'longitude',
        'axis': 'X'
    }

    ds.time.attrs = {
        'long_name': 'Release Time',
        'standard_name': 'time',
        'axis': 'T'
    }

    return ds


def run_lpdm_footprint(receptor_lon, receptor_lat, receptor_height=100, 
                      footprint_bounds=None, resolution_x=0.05, resolution_y=0.05,
                      ztop=15000.0,
                      start_time=None, duration_hours=None,
                      n_particles=1000,
                      met_dir="/home/lwestern/LPDM/",
                      turbulence_scheme='hanna',
                      met='merra2',
                      dt=60,
                      spatial_interp='nearest'):
    """
    Calculate atmospheric footprint using backward LPDM
    
    **Footprint Definition (Height-Weighted Boundary Layer Approach):**
    - Only accumulates particles within planetary boundary layer (z ≤ PBLH)
    - Height-weighted influence: surface particles have 10x more weight than PBL top
    - Time-based weighting: dt per timestep for actual residence time
    - Units: s (weighted residence time emphasizing surface influence)
    
    Args:
        receptor_lon/lat/height: Receptor location and height (m)
        footprint_bounds: ((lat_min,lat_max), (lon_min,lon_max)) or None for auto
        resolution_x: Longitude resolution in degrees (default 0.05° ≈ 5.5 km)
        resolution_y: Latitude resolution in degrees (default 0.05° ≈ 5.5 km)
        ztop: Top height for particle integration (m, default 15000 m)
        start_time: Start time for backward integration (str or datetime64), receptor time.
                   REQUIRED - must be specified
        duration_hours: Duration in hours for backward integration.
                       Must specify either this OR end_time  
        steps_per_hour: How many timesteps per hour for accumulation (default: 6)
        n_particles: Number of particles to release (default: 1000)
        turbulence_scheme: Turbulence parameterization ('hanna', 'default')
                          - 'hanna': Uses Hanna (1982) equations with wind speed and stability
                          - 'default': Uses original hardcoded constants
        met: Meteorological data source ('merra2' or 'geosfp')
        dt: Timestep in seconds (default: 60)
        spatial_interp: Spatial interpolation method ('nearest' or 'bilinear')
                       - 'nearest': Nearest-neighbor (fast, ~10-20% wind error)
                       - 'bilinear': Bilinear interpolation (10-15% slower, ~5-10% wind error)
    
    Returns:
        FootprintGrid object with accumulated footprint in seconds
        
    Raises:
        ValueError: If start_time is not specified or if neither end_time nor duration_hours is given
        
    Note:
        Function is completely self-contained and does not rely on any global variables.
        All meteorological data cache and turbulence parameters are initialized internally.
    """
    
    # ===== INITIALIZE PARAMETERS AND CACHE =====
    # Physics constants
    g = 9.81 # gravity
    R_gas = 287.05 # gas constant for dry air
    mmair = 0.029  # kg/mol

    # prefixes for met data
    if met == "merra2":
        wind_fn_prefix = "merra2/MERRA2_400.inst3_3d_asm_Nv."
        pblh_fn_prefix = "merra2/MERRA2_400.tavg1_2d_flx_Nx."
    elif met == "geosfp":
        wind_fn_prefix = "geosfp/GEOS.fp.asm.inst3_3d_asm_Nv."
        pblh_fn_prefix = "geosfp/GEOS.fp.asm.tavg1_2d_flx_Nx."
    else:
        raise ValueError(f"Unknown meteorological data source: {met}")

    
    # 🌪️ TURBULENCE SCHEME SELECTION
    print(f"🌪️ Turbulence scheme: {turbulence_scheme}")
    if turbulence_scheme not in ['hanna', 'default']:
        print(f"⚠️ Unknown scheme '{turbulence_scheme}', using 'hanna'")
        turbulence_scheme = 'hanna'
    
    # 🗺️ SPATIAL INTERPOLATION SELECTION
    print(f"🗺️ Spatial interpolation: {spatial_interp}")
    if spatial_interp not in ['nearest', 'bilinear']:
        print(f"⚠️ Unknown interpolation '{spatial_interp}', using 'nearest'")
        spatial_interp = 'nearest'
    
    lat_min, lat_max = footprint_bounds[0]
    lon_min, lon_max = footprint_bounds[1]

    # Initialize the meteorological data cache
    ultra_cache = UltraFastMetDataCache(met_dir, wind_fn_prefix, pblh_fn_prefix, 
                            lat_min, lat_max, lon_min, lon_max)
        
    print("🌍 CALCULATING ATMOSPHERIC FOOTPRINT")
    print("=" * 50)
    print(f"📍 Receptor: {receptor_lat:.3f}°N, {receptor_lon:.3f}°E, {receptor_height}m")
    print(f"🎯 Particles: {n_particles}")
    
    # Handle time specification - require explicit parameters
    if start_time is None:
        raise ValueError("start_time must be specified (e.g., '2020-01-15T00:00')")
    
    # Convert start_time to datetime64
    start_time = np.datetime64(start_time)
    
    # Determine end_time
    end_time = start_time - np.timedelta64(int(duration_hours * 3600), 's')

    # Validate time range
    if start_time <= end_time:
        raise ValueError("start_time must be later than end_time for backward integration")
    
    # Create time array for backward integration
    total_duration_seconds = (start_time - end_time) / np.timedelta64(1, 's')
    n_timesteps_back = int(total_duration_seconds / dt)
    
    print(f"⏰ Time range: {start_time} → {end_time}")
    print(f"⌛ Duration: {total_duration_seconds/3600:.1f} hours ({n_timesteps_back} steps)")
    
    # Calculate reference latitude for coordinate conversion
    ref_lat = receptor_lat
    
    # ===== FOOTPRINT GRID INITIALIZATION =====
    if footprint_bounds is None:
        raise ValueError("Must specify footprint_bounds")
    else:
        lat_min, lat_max = footprint_bounds[0]
        lon_min, lon_max = footprint_bounds[1]
    
    footprint_grid = FootprintGrid((lat_min, lat_max), (lon_min, lon_max), 
                                  resolution_x, resolution_y)
    
    print(f"🗺️ Grid: {len(footprint_grid.lat_centers)}×{len(footprint_grid.lon_centers)} cells")
    print(f"📐 Resolution: {resolution_y:.3f}° lat × {resolution_x:.3f}° lon")
    print()
    
    # Set some default turbulence parameters (will be overridden if using dynamic schemes)
    sigma2_u = 30.0
    sigma2_v = 30.0
    tau_L_u = 300.0
    tau_L_v = 300.0
    # Meso turbulence 
    met_interval_s = 3*3600
    tau_meso = 0.5 * met_interval_s  # 1.5h if met interval is 3h
    
    # ===== PARTICLE INITIALIZATION =====
    # Initialize particles at receptor location
    x_current, y_current = degrees_to_meters(receptor_lon, receptor_lat, ref_lat=ref_lat)
    x_current = np.full(n_particles, x_current)  # Convert to array
    y_current = np.full(n_particles, y_current)  
    z_current = np.full(n_particles, receptor_height)
    
    # Initialize turbulent velocities (random)
    u_turb_current = np.random.normal(0, np.sqrt(sigma2_u), n_particles)
    v_turb_current = np.random.normal(0, np.sqrt(sigma2_v), n_particles)
    w_turb_current = np.random.normal(0, 1.0, n_particles)  # Adjust as needed
    
    print("Starting backward transport simulation...")
    
    # ===== BACKWARD TRANSPORT LOOP =====
    for t in range(n_timesteps_back):

        # Number of particles in domain
        n_particles_domain = len(x_current)

        # Calculate current time (backward from start_time)
        current_time = start_time - np.timedelta64(int(t * dt), 's')
        dt_effective = dt  # Positive for turbulence calculations and integration
        
        # Convert particle positions to lat/lon for data lookup
        current_lons, current_lats = meters_to_degrees(x_current, y_current, ref_lat=ref_lat)
        
        # Interpolate meteorological data
        u_3d, v_3d, omega_3d, T_3d, height_3d, PL_3d, rho_3d, ps_2d, pblh_xy, ustar_xy, \
            Ts_xy, heatflux_xy, sourfaceroughness_xy, x1d, y1d, lev1d = \
            ultra_cache.get_interpolated_data_ultra_fast(current_time)
        
        # Create spatial cache for interpolation
        lat2d = ultra_cache.coordinate_cache['lat2d']
        lon2d = ultra_cache.coordinate_cache['lon2d']
        spatial_cache = create_spatial_lookup_cache(u_3d, lat2d, lon2d)
        
        # Get wind data at particle locations
        u_vals = u_3d.values
        v_vals = v_3d.values
        omega_vals = omega_3d.values
        T_vals = T_3d.values
        ps_vals = ps_2d.values
        height_vals = height_3d.values
        press_vals = PL_3d.values
        rho_vals = rho_3d.values
        ustar_vals = ustar_xy.values
        Ts_vals = Ts_xy.values
        heatflux_vals = heatflux_xy.values
        surface_roughness_vals = sourfaceroughness_xy.values

        # Spatial indexing - convert particle positions back to lat/lon
        # and find grid indices with chosen interpolation method
        current_lons, current_lats = meters_to_degrees(x_current, y_current, ref_lat=ref_lat)
        
        if spatial_interp == 'bilinear':
            # ===== BILINEAR INTERPOLATION WITH VERTICAL LOG-LINEAR =====
            # Get indices and weights for bilinear interpolation
            from .utils import get_bilinear_indices_and_weights, bilinear_interpolate_2d, interpolate_vertical_log_linear
            
            lat_idx0, lat_idx1, lat_weight = get_bilinear_indices_and_weights(
                current_lats, spatial_cache['lat_coords'],
                spatial_cache['lat_min'], spatial_cache['lat_max'], spatial_cache['nlat'])
            
            lon_idx0, lon_idx1, lon_weight = get_bilinear_indices_and_weights(
                current_lons, spatial_cache['lon_coords'],
                spatial_cache['lon_min'], spatial_cache['lon_max'], spatial_cache['nlon'])
            
            # For vertical interpolation, we need to do it at each of the 4 horizontal corners
            # then blend the results with horizontal weights
            # This is the proper trilinear interpolation
            
            # Get all 4 corner indices
            y_corners = np.stack([lat_idx0, lat_idx0, lat_idx1, lat_idx1], axis=1)  # (n_particles, 4)
            x_corners = np.stack([lon_idx0, lon_idx1, lon_idx0, lon_idx1], axis=1)  # (n_particles, 4)
            h_weights = np.stack([
                (1 - lon_weight) * (1 - lat_weight),  # Corner 00
                lon_weight * (1 - lat_weight),         # Corner 01
                (1 - lon_weight) * lat_weight,         # Corner 10
                lon_weight * lat_weight                # Corner 11
            ], axis=1)  # (n_particles, 4)
            
            # Initialize arrays for vertically interpolated values
            n_particles_domain = len(z_current)
            u_vals_interp = np.zeros(n_particles_domain)
            v_vals_interp = np.zeros(n_particles_domain)
            omega_result = np.zeros(n_particles_domain)
            T_result = np.zeros(n_particles_domain)
            p_particles = np.zeros(n_particles_domain)
            
            # For each of the 4 corners, do vertical interpolation then blend
            for corner in range(4):
                y_idx = y_corners[:, corner]
                x_idx = x_corners[:, corner]
                weight = h_weights[:, corner]
                
                # Vertical log-linear interpolation at this corner
                u_interp_corner, _ = interpolate_vertical_log_linear(u_vals, height_vals, z_current, x_idx, y_idx)
                v_interp_corner, _ = interpolate_vertical_log_linear(v_vals, height_vals, z_current, x_idx, y_idx)
                omega_interp_corner, _ = interpolate_vertical_log_linear(omega_vals, height_vals, z_current, x_idx, y_idx)
                T_interp_corner, _ = interpolate_vertical_log_linear(T_vals, height_vals, z_current, x_idx, y_idx)
                p_interp_corner, lev_idx = interpolate_vertical_log_linear(press_vals, height_vals, z_current, x_idx, y_idx)
                
                # Blend with horizontal weight
                u_vals_interp += weight * u_interp_corner
                v_vals_interp += weight * v_interp_corner
                omega_result += weight * omega_interp_corner
                T_result += weight * T_interp_corner
                p_particles += weight * p_interp_corner
            
            # For 2D surface fields, use standard bilinear (no vertical dimension)
            ustar_particles = bilinear_interpolate_2d(
                ustar_vals, lat_idx0, lat_idx1, lon_idx0, lon_idx1, lat_weight, lon_weight)
            heatflux_particles = bilinear_interpolate_2d(
                heatflux_vals, lat_idx0, lat_idx1, lon_idx0, lon_idx1, lat_weight, lon_weight)
            surface_roughness_particles = bilinear_interpolate_2d(
                surface_roughness_vals, lat_idx0, lat_idx1, lon_idx0, lon_idx1, lat_weight, lon_weight)
            T_surface = bilinear_interpolate_2d(
                Ts_vals, lat_idx0, lat_idx1, lon_idx0, lon_idx1, lat_weight, lon_weight)
            pblh_at_particles = bilinear_interpolate_2d(
                pblh_xy.values, lat_idx0, lat_idx1, lon_idx0, lon_idx1, lat_weight, lon_weight)
            
            # For turbulence calculations that need grid indices, use center point
            y_indices_center = ((lat_idx0 + lat_idx1) / 2).astype(np.int32)
            x_indices_center = ((lon_idx0 + lon_idx1) / 2).astype(np.int32)
            height_agl_profiles = height_vals[:, y_indices_center, x_indices_center]
            height_diffs = np.abs(height_agl_profiles - z_current[np.newaxis, :])
            lev_indices = np.argmin(height_diffs, axis=0)
            
            # Calculate layer-averaged density (use center point for simplicity)
            rho_particle_layer = np.array([rho_vals[lev:, y_indices_center[i], x_indices_center[i]].mean() 
                                           for i, lev in enumerate(lev_indices)])
            
            # Use center indices for turbulence calculations that need x,y indices
            y_indices = y_indices_center
            x_indices = x_indices_center
            
        else:
            # ===== NEAREST-NEIGHBOR (original method) =====
            # Find nearest grid indices using searchsorted + vectorized correction
            lat_indices_raw = np.searchsorted(spatial_cache['lat_coords'], current_lats)
            lon_indices_raw = np.searchsorted(spatial_cache['lon_coords'], current_lons)
            
            # Refine to nearest neighbor (vectorized)
            lat_indices = lat_indices_raw.copy()
            valid_lat = (lat_indices_raw > 0) & (lat_indices_raw < spatial_cache['nlat'])
            if np.any(valid_lat):
                dist_below = np.abs(current_lats[valid_lat] - spatial_cache['lat_coords'][lat_indices_raw[valid_lat]-1])
                dist_above = np.abs(current_lats[valid_lat] - spatial_cache['lat_coords'][lat_indices_raw[valid_lat]])
                closer_below = dist_below < dist_above
                lat_indices[valid_lat] = np.where(closer_below, lat_indices_raw[valid_lat]-1, lat_indices_raw[valid_lat])
            
            lon_indices = lon_indices_raw.copy()
            valid_lon = (lon_indices_raw > 0) & (lon_indices_raw < spatial_cache['nlon'])
            if np.any(valid_lon):
                dist_below = np.abs(current_lons[valid_lon] - spatial_cache['lon_coords'][lon_indices_raw[valid_lon]-1])
                dist_above = np.abs(current_lons[valid_lon] - spatial_cache['lon_coords'][lon_indices_raw[valid_lon]])
                closer_below = dist_below < dist_above
                lon_indices[valid_lon] = np.where(closer_below, lon_indices_raw[valid_lon]-1, lon_indices_raw[valid_lon])
            
            # Clip to valid range
            lat_indices = np.clip(lat_indices, 0, spatial_cache['nlat'] - 1)
            lon_indices = np.clip(lon_indices, 0, spatial_cache['nlon'] - 1)
            
            # For indexing into arrays which are [y, x] format
            y_indices = lat_indices
            x_indices = lon_indices
            
            # Extract 2D surface fields (no vertical interpolation needed)
            ustar_particles = ustar_vals[y_indices, x_indices]
            heatflux_particles = heatflux_vals[y_indices, x_indices]
            surface_roughness_particles = surface_roughness_vals[y_indices, x_indices]
            T_surface = Ts_vals[y_indices, x_indices]
            pblh_at_particles = pblh_xy.values[y_indices, x_indices]
            
            # Extract meteorological variables at particle locations
            height_agl_profiles = height_vals[:, y_indices, x_indices]
            height_diffs = np.abs(height_agl_profiles - z_current[np.newaxis, :])
            lev_indices = np.argmin(height_diffs, axis=0)
            
            # Extract 3D fields at particle levels
            p_particles = press_vals[lev_indices, y_indices, x_indices]
            u_vals_interp = u_vals[lev_indices, y_indices, x_indices]
            v_vals_interp = v_vals[lev_indices, y_indices, x_indices]
            omega_result = omega_vals[lev_indices, y_indices, x_indices]
            T_result = T_vals[lev_indices, y_indices, x_indices]
            
            # Calculate layer-averaged density
            rho_particle_layer = np.array([rho_vals[lev:, y_indices[i], x_indices[i]].mean() 
                                           for i, lev in enumerate(lev_indices)])
        
        # Convert omega to w using correct formula (common to both methods)
        # Convert omega to w using correct formula (common to both methods)
        w_wind = -omega_result * (R_gas * T_result) / (g * p_particles)
        w_wind = np.clip(w_wind, -1, 1) # Surface winds can sometimes blow up with Omega conversion
        
        # For BACKWARD integration, reverse the mean winds (this makes particles go backward in time)
        u_wind = -u_vals_interp
        v_wind = -v_vals_interp
        w_wind = -w_wind # Note: already computed above, now reverse it
        
        # 🌪️ CALCULATE TURBULENCE AT EACH PARTICLE LOCATION
        if turbulence_scheme == 'hanna':
            sigma2_u_current, sigma2_v_current, sigma2_w_current, tau_L_u_current, tau_L_v_current, tau_L_w_current = \
                        calculate_turbulence_at_particles_fast(x_indices, y_indices, z_current, p_particles, pblh_at_particles, 
                                           u_3d, v_3d, height_3d, rho_vals,
                                           T_surface, heatflux_particles, current_lats, ustar_particles, surface_roughness_particles,
                                           scheme='hanna')
        else:
            # Use constant values for default scheme
            sigma2_u_current = np.full(n_particles_domain, sigma2_u)
            sigma2_v_current = np.full(n_particles_domain, sigma2_v)
            tau_L_u_current = np.full(n_particles_domain, tau_L_u)
            tau_L_v_current = np.full(n_particles_domain, tau_L_v)
        

        # Enforce minimum tau for numerical stability (tau >= dt/2) if requested
        min_tau_allowed = dt_effective / 2.0
        # Ensure arrays and scalars are handled consistently
        tau_L_u_current = np.maximum(tau_L_u_current, min_tau_allowed)
        tau_L_v_current = np.maximum(tau_L_v_current, min_tau_allowed)
        tau_L_w_current = np.maximum(tau_L_w_current, min_tau_allowed)
        # Ensure mesoscale timescale also respects the minimum
        tau_meso = max(tau_meso, min_tau_allowed)

        # Proper Langevin equation implementation with exponential decay
        # Horizontal (now dynamic parameters!)
        decay_u = np.exp(-dt_effective / tau_L_u_current)
        decay_v = np.exp(-dt_effective / tau_L_v_current)
        noise_amp_u = np.sqrt(sigma2_u_current * (1 - decay_u**2))
        noise_amp_v = np.sqrt(sigma2_v_current * (1 - decay_v**2))
        
        # Vertical (dynamic parameters)
        decay_w = np.exp(-dt_effective / tau_L_w_current)
        noise_amp_w = np.sqrt(sigma2_w_current * (1 - decay_w**2))
        
        # Generate white noise
        xi_u = np.random.normal(0, 1, size=n_particles_domain)
        xi_v = np.random.normal(0, 1, size=n_particles_domain)
        xi_w = np.random.normal(0, 1, size=n_particles_domain)
        
        # Update turbulent velocities using proper Langevin equation
        u_turb_current = u_turb_current * decay_u + noise_amp_u * xi_u
        v_turb_current = v_turb_current * decay_v + noise_amp_v * xi_v
        w_turb_current = w_turb_current * decay_w + noise_amp_w * xi_w

        # Add draft correction term for vertical turbulence
        drift_correction = calculate_drift_correction_hanna(
                x_indices, y_indices, lev_indices,
                height_vals, press_vals, rho_vals,
                u_3d, v_3d, pblh_xy,
                lat2d,
                ustar_xy,
                heatflux_vals, Ts_vals
            )

        w_turb_current += drift_correction * dt_effective

        # Add mesoscale turbulence term, given the coarse resolution  
        sigma2_meso = calculate_mesoscale_turbulence(x_indices, y_indices, z_current,
                                   u_3d, v_3d, lev_indices, turbmeso=0.125, z_decay_m=4000)
         
        # Generate additional random perturbations
        # Initialize mesoscale velocities if first timestep
        if t == 0:
            u_meso_current = np.zeros(n_particles_domain)
            v_meso_current = np.zeros(n_particles_domain)
            w_meso_current = np.zeros(n_particles_domain)
        
        # Mesoscale Ornstein-Uhlenbeck process (proper correlated turbulence)
        decay_meso = np.exp(-dt_effective / tau_meso)
        noise_amp_meso = np.sqrt(sigma2_meso * (1 - decay_meso**2))
        sigma2_w_meso = (0.5 * np.sqrt(sigma2_meso))**2 # Say sigma2_w_meso approx half horizontal
        noise_amp_meso_w = np.sqrt(sigma2_w_meso * (1 - decay_meso**2))
        
        xi_meso_u = np.random.normal(0, 1, size=n_particles_domain)
        xi_meso_v = np.random.normal(0, 1, size=n_particles_domain)
        xi_meso_w = np.random.normal(0, 1, size=n_particles_domain)
        
        # Update mesoscale velocities with OU process 
        u_meso_current = u_meso_current * decay_meso + noise_amp_meso * xi_meso_u
        v_meso_current = v_meso_current * decay_meso + noise_amp_meso * xi_meso_v
        w_meso_current = w_meso_current * decay_meso + noise_amp_meso_w * xi_meso_w

        # Add mesoscale to total turbulent velocity
        u_turb_current += u_meso_current
        v_turb_current += v_meso_current
        w_turb_current += w_meso_current
        
        # Apply PBL boundary interaction
        w_turb_current, _ = pbl_boundary_interaction(z_current, w_turb_current, 
                                                     pblh_at_particles, dt_effective, entrain_rate=0.2)

        # Total velocities
        u_total = u_wind + u_turb_current
        v_total = v_wind + v_turb_current
        w_total = w_wind + w_turb_current
        
        # Update positions using proper integration (backward in time!)
        # Note: winds are reversed, so positive dt with negative winds moves particles backward
        x_current = x_current + u_total * dt_effective
        y_current = y_current + v_total * dt_effective
        z_current = z_current + w_total * dt_effective
        
        # Reflect particles at vertical boundaries
        z_current, w_turb_current = vertical_boundary_reflection(z_current, w_turb_current, ztop)
        
        # ===== BOUNDARY LAYER FOOTPRINT ACCUMULATION WITH HEIGHT WEIGHTING =====
        # Convert current positions to lat/lon
        current_lons, current_lats = meters_to_degrees(x_current, y_current, ref_lat=ref_lat)
        
        # Get PBLH at current particle locations for boundary layer constraint
        pblh_current = pblh_xy.values[y_indices, x_indices]
        
        # BOUNDARY LAYER CONSTRAINT: Only accumulate particles within boundary layer
        in_boundary_layer = z_current <= pblh_current
        
        if np.any(in_boundary_layer):
            # Extract particles within boundary layer
            bl_lats = current_lats[in_boundary_layer]
            bl_lons = current_lons[in_boundary_layer]
            bl_pblh = pblh_current[in_boundary_layer]
            # Minimum 200m for footprint physics
            # Met data sometimes has very shallow PBLs over mountainous regions -- crude but quick fix
            bl_pblh = np.maximum(bl_pblh, 200.0)  
            
            # Use STILT-like approach (Lin et al, 2003)
            rho_air = rho_particle_layer[in_boundary_layer]

            weights = (mmair / (bl_pblh * rho_air)) * (dt_effective / n_particles)

            if not isinstance(weights, np.ndarray):
                bl_lats = np.array([bl_lats])
                bl_lons = np.array([bl_lons])
                weights = np.array([weights])

            # Add to footprint grid (only boundary layer particles with height weighting)
            footprint_grid.add_particles(bl_lats, bl_lons, weights)
        

        # If any particles have escaped above ztop, or lat/lon bounds, remove them 
        mask_top_bound = z_current <= ztop
        mask_lat_bound = np.logical_and(current_lats >= lat_min, current_lats <= lat_max)
        mask_lon_bound = np.logical_and(current_lons >= lon_min, current_lons <= lon_max)
        mask_within_bounds = mask_top_bound & mask_lat_bound & mask_lon_bound
        if not np.any(mask_within_bounds):
            print("All particles have exited the domain.")
            break
        x_current = x_current[mask_within_bounds]
        y_current = y_current[mask_within_bounds]
        z_current = z_current[mask_within_bounds]
        u_turb_current = u_turb_current[mask_within_bounds]
        v_turb_current = v_turb_current[mask_within_bounds]
        w_turb_current = w_turb_current[mask_within_bounds] 
        u_meso_current = u_meso_current[mask_within_bounds]
        v_meso_current = v_meso_current[mask_within_bounds]
        w_meso_current = w_meso_current[mask_within_bounds]


        # Progress indicator with safety check
        if n_timesteps_back > 10 and t % max(1, n_timesteps_back // 10) == 0:
            hours_complete = t * dt / 3600
            print(f"  Progress: {t/n_timesteps_back*100:.0f}% ({hours_complete:.1f} hours back)")
    
    print(f"✅ Footprint calculation complete!")

    return footprint_grid
