"""Utility functions for coordinate transformations and data handling."""

import numpy as np
from ._accelerated import vertical_counts_3d, vertical_counts_2d, nearest_levels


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

    if n_coords == 1:
        indices = np.zeros(n_particles, dtype=np.int32)
        return indices, indices.copy(), np.zeros(n_particles)

    if n_coords > 1 and coords[1] < coords[0]:
        ascending_coords = coords[::-1]
        asc_idx1 = np.searchsorted(ascending_coords, values, side='right')
        asc_idx1 = np.clip(asc_idx1, 1, n_coords - 1)
        asc_idx0 = asc_idx1 - 1
        idx0 = n_coords - 1 - asc_idx1
        idx1 = n_coords - 1 - asc_idx0
    else:
        idx1 = np.searchsorted(coords, values, side='right')
        idx1 = np.clip(idx1, 1, n_coords - 1)
        idx0 = idx1 - 1

    coord0 = coords[idx0]
    coord1 = coords[idx1]
    dcoord = np.where(coord1 == coord0, 1.0, coord1 - coord0)
    weights = (values - coord0) / dcoord
    weights = np.clip(weights, 0.0, 1.0)

    return idx0.astype(np.int32), idx1.astype(np.int32), weights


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


def _vertical_brackets(heights, z, indices, include_equal=False):
    """Bracket monotonic columns without gathering a level-by-particle array.

    ``indices`` selects the nonvertical dimensions. Small batches use a
    column scan; larger batches use a vectorized binary search.
    """
    nlev = heights.shape[0]
    ascending = heights[(-1, *indices)] > heights[(0, *indices)]
    if vertical_counts_3d is not None:
        if heights.ndim == 3:
            count, ascending = vertical_counts_3d(heights, z, *indices, include_equal)
        else:
            count, ascending = vertical_counts_2d(heights, z, indices[0], include_equal)
    elif len(z) < 128:
        profiles = heights[(slice(None), *indices)]
        before = np.where(ascending[None, :], profiles < z, profiles > z)
        if include_equal:
            before |= profiles == z
        count = np.sum(before, axis=0)
    else:
        left = np.zeros(len(z), dtype=np.intp)
        right = np.full(len(z), nlev, dtype=np.intp)
        for _ in range(nlev.bit_length()):
            active = left < right
            mid = (left + right) // 2
            value = heights[(np.minimum(mid, nlev - 1), *indices)]
            before = np.where(ascending, value < z, value > z)
            if include_equal:
                before |= value == z
            left = np.where(active & before, mid + 1, left)
            right = np.where(active & ~before, mid, right)
        count = left
    first = np.clip(count - 1, 0, max(nlev - 2, 0))
    second = np.minimum(first + 1, nlev - 1)
    return first, second, ascending, count


def nearest_vertical_indices(height_3d, z_particles, x_indices, y_indices):
    """Nearest native level, preserving the first-index tie convention."""
    if nearest_levels is not None:
        return nearest_levels(height_3d, z_particles, y_indices, x_indices)
    indices = (y_indices, x_indices)
    first, second, _, _ = _vertical_brackets(height_3d, z_particles, indices)
    dfirst = np.abs(height_3d[(first, *indices)] - z_particles)
    dsecond = np.abs(height_3d[(second, *indices)] - z_particles)
    return np.where(dfirst <= dsecond, first, second)


def vertical_log_linear_weights(height_3d, z_particles, x_indices, y_indices):
    """Reusable native-level indices and log-height interpolation weights."""
    first, second, ascending, count = _vertical_brackets(
        height_3d, z_particles, (y_indices, x_indices))
    nlev = height_3d.shape[0]
    above_top = np.where(ascending, count == nlev, count == 0)
    top = np.where(ascending, nlev - 1, 0)
    first = np.where(above_top, top, first)
    second = np.where(above_top, top, second)
    below = np.where(ascending, first, second).astype(np.int32)
    above = np.where(ascending, second, first).astype(np.int32)
    height_below = height_3d[below, y_indices, x_indices]
    height_above = height_3d[above, y_indices, x_indices]
    log_below = np.log(np.maximum(height_below, 1.0))
    log_above = np.log(np.maximum(height_above, 1.0))
    weights = np.where(
        below == above, 0.,
        (np.log(np.maximum(z_particles, 1.0)) - log_below)
        / np.maximum(log_above - log_below, 1e-10))
    return below, above, np.clip(weights, -2., 2.)


def apply_vertical_weights(field_3d, x_indices, y_indices, lookup):
    """Sample a field using a previously calculated vertical lookup."""
    below, above, weights = lookup
    return (field_3d[below, y_indices, x_indices] * (1. - weights)
            + field_3d[above, y_indices, x_indices] * weights)


def interpolate_vertical_log_linear(field_3d, height_3d, z_particles, x_indices, y_indices):
    """
    Log-linear vertical interpolation in monotonic height coordinates.
    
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
    lookup = vertical_log_linear_weights(height_3d, z_particles, x_indices, y_indices)
    return apply_vertical_weights(field_3d, x_indices, y_indices, lookup), lookup[0]


def advect_spherical(lons, lats, east_displacement, north_displacement, R=6371000.):
    """Move local east/north displacements on a sphere using midpoint latitude.

    Longitude is kept unwrapped for regional domains. A domain containing a
    pole requires a different coordinate chart and is rejected by the runner.
    """
    lat_new = np.asarray(lats) + np.rad2deg(np.asarray(north_displacement) / R)
    mid_lat = 0.5 * (np.asarray(lats) + lat_new)
    cosine = np.cos(np.deg2rad(mid_lat))
    if np.any(np.abs(cosine) < 1e-8) or np.any(np.abs(lat_new) >= 90.):
        raise ValueError("Particle crossed a geographic pole; use a domain away from the poles")
    lon_new = np.asarray(lons) + np.rad2deg(np.asarray(east_displacement) / (R * cosine))
    return lon_new, lat_new


def horizontal_gradients(field, lat_coords, lon_coords, R=6371000.):
    """East/north spatial derivatives per metre on a regular geographic grid."""
    field = np.asarray(field, dtype=float)
    lat, lon = np.deg2rad(lat_coords), np.deg2rad(lon_coords)
    if len(lon) > 1:
        dx = np.gradient(field, lon, axis=-1) / (R * np.cos(lat)[:, None])
    else:
        dx = np.zeros_like(field)
    if len(lat) > 1:
        dy = np.gradient(field, lat, axis=-2) / R
    else:
        dy = np.zeros_like(field)
    return dx, dy
