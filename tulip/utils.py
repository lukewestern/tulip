"""Utility functions for coordinate transformations and data handling."""

import numpy as np


def degrees_to_metres(lons, lats, ref_lat=None, R=6371000):
    """Convert lat/lon to approximate metres using equirectangular projection
    
    Args:
        lons, lats: Longitude and latitude arrays (degrees)
        ref_lat: Reference latitude for projection (degrees). If None, uses mean of lats.
        R: Earth radius in metres (default: 6371000)
    
    Returns:
        x, y: Position arrays in metres
    """
    if ref_lat is None:
        ref_lat = np.mean(lats)
    
    # Convert to radians and then to metres using reference latitude
    x = np.deg2rad(lons) * R * np.cos(np.deg2rad(ref_lat))
    y = np.deg2rad(lats) * R
    return x, y


def metres_to_degrees(x, y, ref_lat=None, R=6371000):
    """Convert x,y to lat/lon using the same reference latitude
    
    Args:
        x, y: Position arrays in metres
        ref_lat: Reference latitude for projection (degrees). Must match degrees_to_metres call.
        R: Earth radius in metres (default: 6371000)
    
    Returns:
        lons, lats: Longitude and latitude arrays (degrees)
    """
    if ref_lat is None:
        raise ValueError("ref_lat must be specified for metres_to_degrees conversion")
    
    # Reverse the conversion using the same reference latitude
    lons = np.rad2deg(x / (R * np.cos(np.deg2rad(ref_lat))))
    lats = np.rad2deg(y / R)
    return lons, lats


def create_spatial_lookup_cache(u_field, lat2d, lon2d):
    """
    Pre-compute spatial lookup structures for interpolation
    
    Parameters:
    -----------
    u_field : xarray.DataArray
        Field with coordinates (lev, y, x)
    lat2d : np.ndarray
        2D meshgrid of latitudes (shape: [nlat, nlon])
    lon2d : np.ndarray
        2D meshgrid of longitudes (shape: [nlat, nlon])
        
    Returns:
    --------
    dict : Cache with spatial lookup information
    """
    # Extract 1D lat/lon arrays from the 2D meshgrids
    lat_coords = lat2d[:, 0]  # First column gives all latitudes
    lon_coords = lon2d[0, :]  # First row gives all longitudes
    
    # Pre-compute grid spacing for bilinear interpolation
    dlat = lat_coords[1] - lat_coords[0] if len(lat_coords) > 1 else 1.0
    dlon = lon_coords[1] - lon_coords[0] if len(lon_coords) > 1 else 1.0
    
    return {
        'lat_coords': lat_coords,
        'lon_coords': lon_coords,
        'lat_min': lat_coords[0],
        'lat_max': lat_coords[-1],
        'lon_min': lon_coords[0],
        'lon_max': lon_coords[-1],
        'nlat': len(lat_coords),
        'nlon': len(lon_coords),
        'dlat': dlat,
        'dlon': dlon
    }


def get_bilinear_indices_and_weights(values, coords, coord_min, coord_max, n_coords):
    """
    Vectorized bilinear interpolation index and weight calculation
    
    For each value, finds the two bracketing grid points and computes
    interpolation weights. Fully vectorized for performance.
    
    Args:
        values: (n_particles,) array of positions to interpolate
        coords: (n_coords,) array of grid coordinates (must be sorted)
        coord_min: Minimum coordinate value
        coord_max: Maximum coordinate value
        n_coords: Number of grid coordinates
        
    Returns:
        idx0: (n_particles,) lower bracket indices
        idx1: (n_particles,) upper bracket indices  
        weights: (n_particles,) interpolation weights (0=use idx0, 1=use idx1)
    """
    n_particles = len(values)
    
    # Find bracketing indices using searchsorted (O(log n) lookup)
    idx1 = np.searchsorted(coords, values, side='right')
    
    # Clip to valid range [1, n_coords-1]
    # idx1=0 means value < coords[0] (extrapolate from first two points)
    # idx1=n_coords means value > coords[-1] (extrapolate from last two points)
    idx1 = np.clip(idx1, 1, n_coords - 1)
    idx0 = idx1 - 1
    
    # Compute interpolation weights
    # weight = (value - coord0) / (coord1 - coord0)
    coord0 = coords[idx0]
    coord1 = coords[idx1]
    dcoord = coord1 - coord0
    
    # Avoid division by zero (shouldn't happen with regular grid, but be safe)
    dcoord = np.where(dcoord == 0, 1.0, dcoord)
    
    weights = (values - coord0) / dcoord
    
        # Clip weights to [0, 1]: boundary particles snap to the nearest edge cell (no extrapolation)
    weights = np.clip(weights, 0.0, 1.0)
    
    return idx0.astype(np.int32), idx1.astype(np.int32), weights.astype(np.float32)


def bilinear_interpolate_2d(field_2d, lat_idx0, lat_idx1, lon_idx0, lon_idx1, 
                           lat_weight, lon_weight):
    """
    Vectorized bilinear interpolation of 2D field
    
    Interpolates values at particle positions using the four surrounding grid points.
    Fully vectorized for performance.
    
    Args:
        field_2d: (nlat, nlon) 2D field to interpolate
        lat_idx0, lat_idx1: (n_particles,) latitude bracket indices
        lon_idx0, lon_idx1: (n_particles,) longitude bracket indices
        lat_weight: (n_particles,) latitude interpolation weights
        lon_weight: (n_particles,) longitude interpolation weights
        
    Returns:
        (n_particles,) interpolated values
    """
    # Get values at four corners of each grid cell
    v00 = field_2d[lat_idx0, lon_idx0]  # Lower-left
    v01 = field_2d[lat_idx0, lon_idx1]  # Lower-right
    v10 = field_2d[lat_idx1, lon_idx0]  # Upper-left
    v11 = field_2d[lat_idx1, lon_idx1]  # Upper-right
    
    # Bilinear interpolation formula:
    # f(x,y) = (1-wx)(1-wy)f00 + wx(1-wy)f01 + (1-wx)wy f10 + wx*wy*f11
    result = ((1 - lon_weight) * (1 - lat_weight) * v00 +
              lon_weight * (1 - lat_weight) * v01 +
              (1 - lon_weight) * lat_weight * v10 +
              lon_weight * lat_weight * v11)
    
    return result


def bilinear_interpolate_3d(field_3d, lev_idx, lat_idx0, lat_idx1, lon_idx0, lon_idx1,
                           lat_weight, lon_weight):
    """
    Vectorized bilinear interpolation of 3D field at specific levels
    
    Interpolates values at particle positions using the four surrounding grid points
    at each particle's vertical level. Fully vectorized for performance.
    
    Args:
        field_3d: (nlev, nlat, nlon) 3D field to interpolate
        lev_idx: (n_particles,) vertical level indices
        lat_idx0, lat_idx1: (n_particles,) latitude bracket indices
        lon_idx0, lon_idx1: (n_particles,) longitude bracket indices
        lat_weight: (n_particles,) latitude interpolation weights
        lon_weight: (n_particles,) longitude interpolation weights
        
    Returns:
        (n_particles,) interpolated values
    """
    # Get values at four corners of each grid cell at the particle's level
    v00 = field_3d[lev_idx, lat_idx0, lon_idx0]  # Lower-left
    v01 = field_3d[lev_idx, lat_idx0, lon_idx1]  # Lower-right
    v10 = field_3d[lev_idx, lat_idx1, lon_idx0]  # Upper-left
    v11 = field_3d[lev_idx, lat_idx1, lon_idx1]  # Upper-right
    
    # Bilinear interpolation
    result = ((1 - lon_weight) * (1 - lat_weight) * v00 +
              lon_weight * (1 - lat_weight) * v01 +
              (1 - lon_weight) * lat_weight * v10 +
              lon_weight * lat_weight * v11)
    
    return result


def interpolate_vertical_log_linear(field_3d, height_3d, z_particles, x_indices, y_indices):
    """
    Proper log-linear vertical interpolation in height coordinates.
    
    CRITICAL: MERRA-2 has DECREASING heights with increasing index:
    - Index 0 (lev=1) = TOP of atmosphere (high altitude, large height AGL)
    - Index 71 (lev=72) = near SURFACE (low altitude, small height AGL)
    - Heights DECREASE as index increases!
    
    Args:
        field_3d: (n_lev, n_y, n_x) array of values to interpolate
        height_3d: (n_lev, n_y, n_x) heights AGL at each grid point (DECREASING with index!)
        z_particles: (n_particles,) particle heights AGL
        x_indices, y_indices: (n_particles,) horizontal grid indices
    
    Returns:
        interpolated_values: (n_particles,) interpolated field values
        lev_indices: (n_particles,) indices of lower bracketing level
    """
    n_particles = len(z_particles)
    n_lev = field_3d.shape[0]
    
    # Extract height profiles at each particle's horizontal location
    height_profiles = height_3d[:, y_indices, x_indices]  # (n_lev, n_particles)
    
    # CRITICAL: Heights DECREASE with index in MERRA-2
    # We need to find levels that bracket the particle height
    # Since heights decrease, we search in reverse order
    
    lev_below = np.zeros(n_particles, dtype=np.int32)  # Lower height (higher index)
    lev_above = np.zeros(n_particles, dtype=np.int32)  # Higher height (lower index)
    
    for i in range(n_particles):
        h_profile = height_profiles[:, i]  # Heights DECREASE with index
        z_p = z_particles[i]
        
        # Find levels that bracket particle height
        # Since heights decrease: we want h[above] > z_p > h[below]
        # where above has lower index, below has higher index
        
        # Find first level where height < particle height (higher index = lower height)
        idx_below = np.searchsorted(-h_profile, -z_p)  # Negative for descending search
        
        if idx_below == 0:
            # Particle above highest level (above TOA) - use first level
            lev_above[i] = 0
            lev_below[i] = 0
        elif idx_below >= n_lev:
            # Particle below lowest level (below surface) - EXTRAPOLATE from two lowest levels
            # Use log-linear extrapolation from levels n_lev-2 and n_lev-1
            lev_above[i] = n_lev - 2  # Second-lowest level (higher height)
            lev_below[i] = n_lev - 1  # Lowest level (lower height)
        else:
            # Particle between levels - interpolate
            lev_above[i] = idx_below - 1  # Higher height (lower index)
            lev_below[i] = idx_below      # Lower height (higher index)
    
    # Get values and heights at bracketing levels
    particle_range = np.arange(n_particles)
    field_below = field_3d[lev_below, y_indices, x_indices]
    field_above = field_3d[lev_above, y_indices, x_indices]
    height_below = height_profiles[lev_below, particle_range]
    height_above = height_profiles[lev_above, particle_range]
    
    # Linear interpolation in log-height space (more accurate for atmosphere)
    # Avoid log(0) by using max(height, 1m)
    z_safe = np.maximum(z_particles, 1.0)
    h_below_safe = np.maximum(height_below, 1.0)
    h_above_safe = np.maximum(height_above, 1.0)
    
    # Where levels are the same (extrapolation case), use that value
    same_level = (lev_below == lev_above)
    
    weights = np.where(
        same_level,
        0.0,  # Use lower level value
        (np.log(z_safe) - np.log(h_below_safe)) / 
        np.maximum(np.log(h_above_safe) - np.log(h_below_safe), 1e-10)
    )
    
    # Allow extrapolation for particles below lowest level (negative weights) or above highest (weights > 1)
    # Only clip extreme values for numerical safety
    weights = np.clip(weights, -2.0, 2.0)  # Allow reasonable extrapolation
    
    # Interpolate
    interpolated = field_below * (1.0 - weights) + field_above * weights
    
    return interpolated, lev_below
