"""Footprint calculation and grid management for atmospheric transport."""

import numpy as np
import xarray as xr
from ._met_fields import IndexedField
from ._accelerated import accumulate_segments, advance_particles, finish_particles

from .meteorology import MetDataCache
from .turbulence import (
    calculate_turbulence_at_particles,
    calculate_drift_correction_hanna,
    integrate_ornstein_uhlenbeck,
)
from .transport import (
    pbl_boundary_interaction,
    vertical_boundary_reflection
)
from .utils import (
    create_spatial_lookup_cache,
    get_bilinear_indices_and_weights,
    bilinear_interpolate_2d,
    nearest_vertical_indices,
    vertical_log_linear_weights,
    apply_vertical_weights,
)
from .utils import advect_spherical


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
        lat_indices = np.floor((lats - self.lat_min) / self.resolution_y).astype(np.int32)
        lon_indices = np.floor((lons - self.lon_min) / self.resolution_x).astype(np.int32)
        
        # Clip to valid ranges
        valid = (lat_indices >= 0) & (lat_indices < len(self.lat_centers)) & \
        (lon_indices >= 0) & (lon_indices < len(self.lon_centers)) & \
        (lats >= self.lat_min) & (lats <= self.lat_max) & \
        (lons >= self.lon_min) & (lons <= self.lon_max)
        lat_indices = lat_indices[valid]
        lon_indices = lon_indices[valid]
        weights = weights[valid]
        
        # Accumulate weights into grid
        np.add.at(self.footprint, (lat_indices, lon_indices), weights)

    def add_segment(self, lat0, lon0, z0, lat1, lon1, z1, weights,
                    layer_height, ztop=np.inf):
        """Integrate residence along straight segments, split at cell edges.

        ``weights`` is the contribution for a full segment spent in the source
        layer. Segments end at their first domain/top exit; returned fractions
        locate that exit. Inputs must already be reflected at the ground.
        """
        lat0, lon0, z0, lat1, lon1, z1, weights = np.broadcast_arrays(
            *[np.atleast_1d(np.asarray(a, float)) for a in
              (lat0, lon0, z0, lat1, lon1, z1, weights)])
        if accumulate_segments is not None:
            return accumulate_segments(
                self.footprint, lat0, lon0, z0, lat1, lon1, z1, weights,
                layer_height, ztop, self.lat_min, self.lat_max, self.lon_min, self.lon_max,
                self.resolution_y, self.resolution_x)
        dlats, dlons, dz = lat1 - lat0, lon1 - lon0, z1 - z0
        exit_fraction = np.ones_like(z0)
        for start, delta, lower, upper in (
            (lat0, dlats, self.lat_min, self.lat_max),
            (lon0, dlons, self.lon_min, self.lon_max),
            (z0, dz, 0., ztop),
        ):
            exit_fraction = np.where((start < lower) | (start > upper), 0., exit_fraction)
            moving = delta != 0.
            boundary = np.where(delta > 0., upper, lower)
            crossing = np.divide(boundary - start, delta,
                                 out=np.full_like(delta, np.inf), where=moving)
            exit_fraction = np.minimum(exit_fraction, np.maximum(crossing, 0.))
        enter, leave = np.zeros_like(z0), exit_fraction.copy()
        layer_cross = np.divide(layer_height - z0, dz, out=np.zeros_like(dz), where=dz != 0.)
        enter = np.where(dz < 0., np.maximum(enter, layer_cross), enter)
        leave = np.where(dz > 0., np.minimum(leave, layer_cross), leave)
        leave = np.where((dz == 0.) & (z0 > layer_height), 0., leave)
        enter, leave = np.maximum(enter, 0.), np.maximum(leave, 0.)
        active = np.flatnonzero(enter < leave)
        # Each iteration advances to the next longitude/latitude cell edge.
        while active.size:
            a = active
            probe = enter[a] + np.minimum(1e-8, (leave[a] - enter[a]) / 2.)
            probe_lat = lat0[a] + dlats[a] * probe
            probe_lon = lon0[a] + dlons[a] * probe
            probe_lat = np.nextafter(probe_lat, np.where(dlats[a] < 0., -np.inf, np.inf))
            probe_lon = np.nextafter(probe_lon, np.where(dlons[a] < 0., -np.inf, np.inf))
            yy = np.floor((probe_lat - self.lat_min) / self.resolution_y).astype(int)
            xx = np.floor((probe_lon - self.lon_min) / self.resolution_x).astype(int)
            yy = np.clip(yy, 0, len(self.lat_centers) - 1)
            xx = np.clip(xx, 0, len(self.lon_centers) - 1)
            edge_y = self.lat_min + (yy + (dlats[a] >= 0.)) * self.resolution_y
            edge_x = self.lon_min + (xx + (dlons[a] >= 0.)) * self.resolution_x
            ty = np.divide(edge_y - lat0[a], dlats[a], out=np.full(a.size, np.inf), where=dlats[a] != 0.)
            tx = np.divide(edge_x - lon0[a], dlons[a], out=np.full(a.size, np.inf), where=dlons[a] != 0.)
            end = np.minimum(leave[a], np.minimum(tx, ty))
            end = np.maximum(end, np.minimum(leave[a], enter[a] + 1e-12))
            np.add.at(self.footprint, (yy, xx), weights[a] * (end - enter[a]))
            enter[a] = end
            active = a[enter[a] < leave[a]]
        return exit_fraction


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
    release_time = np.datetime64(release_time, 'ns')

    # Create dataset with coordinates
    ds = xr.Dataset(
        data_vars={
            'srr': (('time', 'latitude', 'longitude'), 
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
            'units': '(mol/mol)/(mol/m2/s)',  
            'long_name': 'source_receptor_relationship',
            'description': 'Footprint grid representing the source-receptor relationship for a given release time. Each cell value represents the contribution of emissions from that location to the receptor at the specified time, in units of (mol/mol)/(mol/m2/s).',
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


def _interpolate_met_to_particle_locations(
    spatial_interp,
    spatial_cache,
    current_lats,
    current_lons,
    z_current,
    u_3d,
    v_3d,
    omega_3d,
    T_3d,
    height_3d,
    PL_3d,
    pblh_xy,
    ustar_xy,
    Ts_xy,
    heatflux_xy,
    surface_roughness_xy,
    vertical_velocity=False,
):
    """Sample met fields at particle positions for nearest or bilinear modes."""
    if spatial_interp == 'bilinear':
        # ===== BILINEAR INTERPOLATION WITH VERTICAL LOG-LINEAR =====
        # Interpolate vertically in log height, then horizontally.
        lat_idx0, lat_idx1, lat_weight = get_bilinear_indices_and_weights(
            current_lats, spatial_cache['lat_coords'],
            spatial_cache['lat_min'], spatial_cache['lat_max'], spatial_cache['nlat'])

        lon_idx0, lon_idx1, lon_weight = get_bilinear_indices_and_weights(
            current_lons, spatial_cache['lon_coords'],
            spatial_cache['lon_min'], spatial_cache['lon_max'], spatial_cache['nlon'])

        # Get all 4 corner indices and horizontal weights
        y_corners = np.stack([lat_idx0, lat_idx0, lat_idx1, lat_idx1], axis=1)
        x_corners = np.stack([lon_idx0, lon_idx1, lon_idx0, lon_idx1], axis=1)
        h_weights = np.stack([
            (1 - lon_weight) * (1 - lat_weight),
            lon_weight * (1 - lat_weight),
            (1 - lon_weight) * lat_weight,
            lon_weight * lat_weight,
        ], axis=1)

        # Batch all 4 corners into single interpolation calls
        n_particles_local = len(z_current)
        n_corners = 4
        x_corners_flat = x_corners.T.ravel()
        y_corners_flat = y_corners.T.ravel()
        z_corners_flat = np.tile(z_current, n_corners)

        # The five fields share the same height brackets and weights.
        vertical_lookup = vertical_log_linear_weights(
            height_3d, z_corners_flat, x_corners_flat, y_corners_flat)
        u_corners_flat, v_corners_flat, omega_corners_flat, T_corners_flat, p_corners_flat = (
            apply_vertical_weights(field, x_corners_flat, y_corners_flat, vertical_lookup)
            for field in (u_3d, v_3d, omega_3d, T_3d, PL_3d))
        if vertical_velocity:
            lowest = spatial_cache.get('lowest_level_indices')
            if lowest is None:
                lowest = np.argmin(height_3d, axis=0)
            low = lowest[y_corners_flat, x_corners_flat]
            low_z = height_3d[low, y_corners_flat, x_corners_flat]
            low_w = omega_3d[low, y_corners_flat, x_corners_flat]
            fraction = np.divide(z_corners_flat, low_z, out=np.ones_like(low_z), where=low_z > 0.)
            omega_corners_flat = np.where(z_corners_flat < low_z, low_w * np.clip(fraction, 0., 1.), omega_corners_flat)

        # Flat arrays are corner-major due to x_corners.T.ravel(); reshape then transpose.
        u_corners = u_corners_flat.reshape((n_corners, n_particles_local)).T
        v_corners = v_corners_flat.reshape((n_corners, n_particles_local)).T
        omega_corners = omega_corners_flat.reshape((n_corners, n_particles_local)).T
        T_corners = T_corners_flat.reshape((n_corners, n_particles_local)).T
        p_corners = p_corners_flat.reshape((n_corners, n_particles_local)).T

        u_vals_interp = np.sum(u_corners * h_weights, axis=1)
        v_vals_interp = np.sum(v_corners * h_weights, axis=1)
        omega_result = np.sum(omega_corners * h_weights, axis=1)
        T_result = np.sum(T_corners * h_weights, axis=1)
        p_particles = np.sum(p_corners * h_weights, axis=1)

        # 2D surface fields use standard bilinear interpolation.
        ustar_particles = bilinear_interpolate_2d(
            ustar_xy, lat_idx0, lat_idx1, lon_idx0, lon_idx1, lat_weight, lon_weight)
        heatflux_particles = bilinear_interpolate_2d(
            heatflux_xy, lat_idx0, lat_idx1, lon_idx0, lon_idx1, lat_weight, lon_weight)
        surface_roughness_particles = bilinear_interpolate_2d(
            surface_roughness_xy, lat_idx0, lat_idx1, lon_idx0, lon_idx1, lat_weight, lon_weight)
        T_surface = bilinear_interpolate_2d(
            Ts_xy, lat_idx0, lat_idx1, lon_idx0, lon_idx1, lat_weight, lon_weight)
        pblh_at_particles = bilinear_interpolate_2d(
            pblh_xy, lat_idx0, lat_idx1, lon_idx0, lon_idx1, lat_weight, lon_weight)

        # Auxiliary column lookups use the closest corner.
        y_indices = np.where(lat_weight <= 0.5, lat_idx0, lat_idx1)
        x_indices = np.where(lon_weight <= 0.5, lon_idx0, lon_idx1)
        lev_indices = nearest_vertical_indices(height_3d, z_current, x_indices, y_indices)
    else:
        # ===== NEAREST-NEIGHBOUR INTERPOLATION =====
        if spatial_cache['nlat'] > 1 and spatial_cache['nlon'] > 1:
            lat0 = spatial_cache['lat_coords'][0]
            lon0 = spatial_cache['lon_coords'][0]
            dlat = spatial_cache['dlat']
            dlon = spatial_cache['dlon']
            lat_indices = np.rint((current_lats - lat0) / dlat).astype(np.int32)
            lon_indices = np.rint((current_lons - lon0) / dlon).astype(np.int32)
        else:
            # Safe fallback for degenerate/single-point dimensions.
            lat_indices = np.searchsorted(spatial_cache['lat_coords'], current_lats).astype(np.int32)
            lon_indices = np.searchsorted(spatial_cache['lon_coords'], current_lons).astype(np.int32)

        lat_indices = np.clip(lat_indices, 0, spatial_cache['nlat'] - 1)
        lon_indices = np.clip(lon_indices, 0, spatial_cache['nlon'] - 1)
        y_indices = lat_indices
        x_indices = lon_indices

        # Extract 2D surface fields directly at nearest indices.
        ustar_particles = ustar_xy[y_indices, x_indices]
        heatflux_particles = heatflux_xy[y_indices, x_indices]
        surface_roughness_particles = surface_roughness_xy[y_indices, x_indices]
        T_surface = Ts_xy[y_indices, x_indices]
        pblh_at_particles = pblh_xy[y_indices, x_indices]

        # Extract 3D fields at nearest vertical level.
        lev_indices = nearest_vertical_indices(height_3d, z_current, x_indices, y_indices)

        p_particles = PL_3d[lev_indices, y_indices, x_indices]
        u_vals_interp = u_3d[lev_indices, y_indices, x_indices]
        v_vals_interp = v_3d[lev_indices, y_indices, x_indices]
        omega_result = omega_3d[lev_indices, y_indices, x_indices]
        if vertical_velocity:
            lowest = spatial_cache.get('lowest_level_indices')
            if lowest is None:
                lowest = np.argmin(height_3d, axis=0)
            low = lowest[y_indices, x_indices]
            low_z = height_3d[low, y_indices, x_indices]
            low_w = omega_3d[low, y_indices, x_indices]
            fraction = np.divide(z_current, low_z, out=np.ones_like(low_z), where=low_z > 0.)
            omega_result = np.where(z_current < low_z, low_w * np.clip(fraction, 0., 1.), omega_result)
        T_result = T_3d[lev_indices, y_indices, x_indices]

    return (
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
    )


def _record_reflected_segment(grid, start, end, seconds, weight_rate, alive, layer, ztop):
    """Record a linear path with a possible elastic ground reflection."""
    lat0, lon0, raw_z0 = start
    lat1, lon1, raw_z1 = end
    dz = raw_z1 - raw_z0
    bounce = raw_z0 * raw_z1 < 0.
    if not np.any(bounce):
        selected = np.flatnonzero(alive & (seconds > 0.))
        if selected.size:
            exit_fraction = grid.add_segment(
                lat0[selected], lon0[selected], np.abs(raw_z0[selected]),
                lat1[selected], lon1[selected], np.abs(raw_z1[selected]),
                weight_rate[selected] * seconds[selected], layer, ztop)
            alive[selected] &= exit_fraction >= 1.
        return
    fraction = np.ones_like(raw_z0)
    np.divide(-raw_z0, dz, out=fraction, where=bounce)
    lat_b = lat0 + fraction * (lat1 - lat0)
    lon_b = lon0 + fraction * (lon1 - lon0)
    z_b = np.where(bounce, 0., np.abs(raw_z1))
    for a, b, length in (
        ((lat0, lon0, np.abs(raw_z0)), (lat_b, lon_b, z_b), seconds * fraction),
        ((lat_b, lon_b, z_b), (lat1, lon1, np.abs(raw_z1)), seconds * (1. - fraction)),
    ):
        selected = np.flatnonzero(alive & (length > 0.))
        if selected.size:
            exit_fraction = grid.add_segment(
                *[q[selected] for q in (*a, *b)],
                weight_rate[selected] * length[selected], layer, ztop)
            alive[selected] &= exit_fraction >= 1.


def run_lpdm_footprint(receptor_lon, receptor_lat, receptor_height=100,
                      footprint_bounds=None, resolution_x=0.1, resolution_y=0.1,
                      ztop=15000.0, start_time=None, duration_hours=None,
                      n_particles=1000, met_dir="/home/lwestern/LPDM/",
                      turbulence_scheme='hanna', met='merra2', dt=300,
                      spatial_interp='nearest', fp_layer_height=100.0,
                      max_substep=120.0):
    """Calculate a backward source-receptor relationship for surface molar flux.

    Receptor height, source-layer height, PBLH and ztop are metres AGL. Bounds
    are ((lat_min, lat_max), (lon_min, lon_max)), with unwrapped longitude and
    neither geographic pole included. Escaping particles are absorbed.

    ``dt`` (seconds) is the maximum meteorology refresh interval. Statistics
    are sampled at each interval's midpoint, with adaptive transport substeps
    no longer than ``max_substep``. Shorter substeps resolve variance gradients,
    near-boundary velocity changes, and shallow layers. OU displacement and
    endpoint velocity are integrated jointly. Residence is split at source
    layer, ground, PBL interface, grid-cell and domain crossings. Air density
    for each contribution is frozen at its substep's starting location.

    The model uses dry Gaussian turbulence, a fixed-interface PBL mapping
    within each substep, and first-order operator splitting for mean vertical
    advection. It does not parameterize subgrid deep convection. Convergence
    with dt/max_substep and particle count must be checked for an application.

    Returns a FootprintGrid in (mol/mol)/(mol/m²/s). The denominator is the
    original released particle count, including particles that have exited.
    """
    if start_time is None or duration_hours is None:
        raise ValueError("start_time and duration_hours must be specified")
    positive = dict(duration_hours=duration_hours, dt=dt, max_substep=max_substep,
                    resolution_x=resolution_x, resolution_y=resolution_y,
                    fp_layer_height=fp_layer_height, ztop=ztop)
    for name, value in positive.items():
        if not np.isfinite(value) or value <= 0.:
            raise ValueError(f"{name} must be finite and > 0")
    if not isinstance(n_particles, (int, np.integer)) or n_particles <= 0:
        raise ValueError("n_particles must be a positive integer")
    if footprint_bounds is None:
        raise ValueError("Must specify footprint_bounds")
    (lat_min, lat_max), (lon_min, lon_max) = footprint_bounds
    if not (-90. < lat_min < lat_max < 90.) or not (0. < lon_max - lon_min <= 360.):
        raise ValueError("Bounds must increase, exclude the poles, and span at most 360 degrees longitude")
    if not (lat_min <= receptor_lat <= lat_max and lon_min <= receptor_lon <= lon_max
            and np.isfinite(receptor_height) and 0. <= receptor_height <= ztop):
        raise ValueError("Receptor must be inside the domain and between ground and ztop")
    if turbulence_scheme not in ('hanna', 'default'):
        raise ValueError("turbulence_scheme must be 'hanna' or 'default'")
    if spatial_interp not in ('nearest', 'bilinear'):
        raise ValueError("spatial_interp must be 'nearest' or 'bilinear'")
    prefixes = {
        'merra2': ('merra2/MERRA2_400.inst3_3d_asm_Nv.', 'merra2/MERRA2_400.tavg1_2d_flx_Nx.'),
        'geosfp': ('geosfp/GEOS.fp.asm.inst3_3d_asm_Nv.', 'geosfp/GEOS.fp.asm.tavg1_2d_flx_Nx.'),
    }
    if met not in prefixes:
        raise ValueError(f"Unknown meteorological data: {met}")
    start_time = np.datetime64(start_time, 'ns')
    if np.isnat(start_time):
        raise ValueError("start_time must be a valid datetime")
    duration = float(duration_hours) * 3600.
    cache = MetDataCache(met_dir, *prefixes[met], lat_min, lat_max, lon_min, lon_max)
    grid = FootprintGrid((lat_min, lat_max), (lon_min, lon_max), resolution_x, resolution_y)
    lons, lats, z = (np.full(n_particles, q, dtype=float) for q in
                     (receptor_lon, receptor_lat, receptor_height))
    u_turb = v_turb = w_turb = None
    elapsed = 0.
    grid.integration_steps = 0
    grid.particle_steps = 0
    backend = 'compiled transport' if advance_particles is not None else 'NumPy transport'
    print(f"Calculating backward footprint: {n_particles} particles, {duration_hours:g} hours, "
          f"{turbulence_scheme} ({backend}; max step {max_substep:g} s)")
    next_progress = 0.1
    while elapsed < duration and z.size:
        interval = min(float(dt), duration - elapsed)
        met_time = start_time - np.timedelta64(int(round((elapsed + interval / 2.) * 1e9)), 'ns')
        fields = getattr(cache, 'get_particle_data', cache.get_interpolated_data)(met_time)
        u3, v3, _, T3, heights, pressure, rho3, h2, ust2, Ts2, H2, rough2 = fields
        w3 = getattr(cache, 'get_vertical_velocity_sampler', cache.get_vertical_velocity)(met_time, fields)
        coords = cache.coordinate_cache
        spatial = create_spatial_lookup_cache(u3, coords['lat2d'], coords['lon2d'])
        # Surface density uses the lowest geometric level in every column.
        # Native columns are monotonic, as required by vertical interpolation.
        ks = np.where(heights[0] < heights[-1], 0, heights.shape[0] - 1)
        spatial['lowest_level_indices'] = ks
        rho_surface = IndexedField(ks.shape, lambda ix: rho3[ks[ix], ix[0], ix[1]])
        turbulence_columns = {}
        # Particle clocks are independent within the frozen met interval.
        # A near-surface particle must not impose its short step on the ensemble.
        all_lons, all_lats, all_z = lons, lats, z
        all_u, all_v, all_w = u_turb, v_turb, w_turb
        clocks = np.zeros(len(z))
        survivors = np.ones(len(z), dtype=bool)
        pending = np.arange(len(z))
        while pending.size:
            lons, lats, z = all_lons[pending], all_lats[pending], all_z[pending]
            if all_u is not None:
                u_turb, v_turb, w_turb = all_u[pending], all_v[pending], all_w[pending]
            sampled = _interpolate_met_to_particle_locations(
                spatial_interp, spatial, lats, lons, z, u3, v3, w3, T3, heights,
                pressure, h2, ust2, Ts2, H2, rough2, vertical_velocity=True)
            xi, yi, ki, pp, um, vm, wm, tp, ust, H, rough, Ts, h = sampled
            density = pp / (287.05 * tp)
            if np.any(~np.isfinite(density) | (density <= 0.)):
                raise ValueError("Invalid particle air density in meteorological data")
            if spatial_interp == 'bilinear':
                y0, y1, wy = get_bilinear_indices_and_weights(lats, spatial['lat_coords'], 0, 0, spatial['nlat'])
                x0, x1, wx = get_bilinear_indices_and_weights(lons, spatial['lon_coords'], 0, 0, spatial['nlon'])
                rho_s = bilinear_interpolate_2d(rho_surface, y0, y1, x0, x1, wy, wx)
            else:
                rho_s = rho_surface[yi, xi]

            def turbulence_at(height, selection=None):
                ix = slice(None) if selection is None else selection
                return calculate_turbulence_at_particles(
                    xi[ix], yi[ix], height, pp[ix], h[ix], u3, v3, heights, rho3,
                    Ts[ix], H[ix], lats[ix], ust[ix], rough[ix],
                    scheme=turbulence_scheme, surface_density=rho_s[ix],
                    column_cache=turbulence_columns,
                    lat_coords=spatial['lat_coords'], lon_coords=spatial['lon_coords'])

            su2, sv2, sw2, tu, tv, tw, gradient = turbulence_at(z)
            if all_u is None or advance_particles is None:
                sigma = np.sqrt(sw2)
                wind_speed = np.hypot(um, vm)
                c = np.divide(um, wind_speed, out=np.ones_like(um), where=wind_speed > 1e-8)
                s = np.divide(vm, wind_speed, out=np.zeros_like(vm), where=wind_speed > 1e-8)
            if all_u is None:
                along = np.random.normal(size=len(z)) * np.sqrt(su2)
                cross = np.random.normal(size=len(z)) * np.sqrt(sv2)
                u_turb, v_turb = c * along - s * cross, s * along + c * cross
                w_turb = np.random.normal(size=len(z)) * sigma
                all_u, all_v, all_w = u_turb.copy(), v_turb.copy(), w_turb.copy()
            in_bl = np.isfinite(h) & (h > 0.) & (z <= h)
            drift = calculate_drift_correction_hanna(
                xi, yi, ki, heights, rho3, u3, sw2, gradient, in_bl, w_turb)
            if advance_particles is not None:
                noise = np.random.normal(size=(6, len(z)))
                step, u_new, v_new, w_new, dz, new_lons, new_lats = advance_particles(
                    lons, lats, z, u_turb, v_turb, w_turb, su2, sv2, sw2, tu, tv, tw,
                    gradient, um, vm, wm, drift, h, interval - clocks[pending],
                    float(max_substep), float(fp_layer_height), noise)
            else:
                vertical_speed = np.abs(w_turb) + np.abs(wm) + 3. * sigma
                # Resolve the local variance length scale and drift acceleration.
                remaining = interval - clocks[pending]
                step = np.minimum(float(max_substep), remaining)
                scale_time = np.divide(0.1 * sigma, np.abs(gradient) * vertical_speed,
                                       out=np.full_like(z, np.inf), where=(np.abs(gradient) * vertical_speed) > 0.)
                drift_time = np.divide(0.2 * sigma, np.abs(drift),
                                       out=np.full_like(z, np.inf), where=np.abs(drift) > 0.)
                layer_depth = np.minimum(np.where(np.isfinite(h) & (h > 0.), h, fp_layer_height), fp_layer_height)
                travel_time = np.divide(0.25 * layer_depth, vertical_speed,
                                        out=np.full_like(z, np.inf), where=vertical_speed > 0.)
                step = np.minimum(np.minimum(step, scale_time), np.minimum(drift_time, travel_time))
                near_boundary = (z < vertical_speed * step) | (np.isfinite(h) & (np.abs(z - h) < vertical_speed * step))
                step = np.where(near_boundary, np.minimum(step, 0.1 * tw), step)
                if np.any(~np.isfinite(step) | (step <= 0.) | ((step < 1e-7) & (remaining > 1e-6))):
                    raise RuntimeError("Turbulence requires an unresolved transport substep; check meteorology")
                noise = np.random.normal(size=(6, len(z)))
                along, cross = c * u_turb + s * v_turb, -s * u_turb + c * v_turb
                along, da = integrate_ornstein_uhlenbeck(along, su2, tu, step, noise[0], noise[1])
                cross, dc = integrate_ornstein_uhlenbeck(cross, sv2, tv, step, noise[2], noise[3])
                w_new, dz = integrate_ornstein_uhlenbeck(w_turb, sw2, tw, step, noise[4], noise[5], drift)
                u_new, v_new = c * along - s * cross, s * along + c * cross
                new_lons, new_lats = advect_spherical(lons, lats,
                    -um * step + c * da - s * dc, -vm * step + s * da + c * dc)
            # Apply the Gaussian interface mapping to the integrated turbulent
            # path. Boundary substeps are short relative to the velocity memory.
            interface = np.where(np.isfinite(h) & (h > 0.), h, np.inf)
            candidates = ((z <= interface) & (z + dz > interface)) | ((z >= interface) & (z + dz < interface))
            below, above = np.ones_like(z), np.ones_like(z)
            if np.any(candidates):
                ids = np.flatnonzero(candidates)
                below[ids] = np.sqrt(turbulence_at(np.nextafter(h[ids], -np.inf), ids)[2])
                above[ids] = np.sqrt(turbulence_at(np.nextafter(h[ids], np.inf), ids)[2])
            if finish_particles is not None:
                pending_next = finish_particles(
                    grid.footprint, lons, lats, z, new_lons, new_lats, u_new, v_new, w_new, dz,
                    wm, h, below, above, step, density, n_particles, fp_layer_height, ztop,
                    lat_min, lat_max, lon_min, lon_max, resolution_y, resolution_x, pending,
                    all_lons, all_lats, all_z, all_u, all_v, all_w, clocks, survivors, interval)
                grid.particle_steps += len(pending)
                pending = pending_next
            else:
                path_w = dz / step
                fraction = np.ones_like(z)
                if np.any(candidates):
                    fraction[ids] = np.clip((h[ids] - z[ids]) / dz[ids], 0., 1.)
                z_turb, mapped_w, transmitted = pbl_boundary_interaction(z, path_w, interface, below, above, step)
                if np.any(candidates):
                    ratio = np.where(path_w > 0., above / below, below / above)
                    w_new = np.where(candidates & transmitted, mapped_w + (w_new - path_w) * ratio,
                                     np.where(candidates, -w_new, w_new))
                raw_end_z = z_turb - wm * step
                lat_b = lats + fraction * (new_lats - lats)
                lon_b = lons + fraction * (new_lons - lons)
                raw_break_z = np.where(candidates, h - wm * step * fraction, raw_end_z)
                alive = np.ones(len(z), dtype=bool)
                weight_rate = 0.029 / (fp_layer_height * density * n_particles)
                _record_reflected_segment(grid, (lats, lons, z), (lat_b, lon_b, raw_break_z),
                                          step * fraction, weight_rate, alive, fp_layer_height, ztop)
                if np.any(candidates):
                    _record_reflected_segment(grid, (lat_b, lon_b, raw_break_z), (new_lats, new_lons, raw_end_z),
                                              step * (1. - fraction), weight_rate, alive, fp_layer_height, ztop)
                w_new = np.where(raw_end_z < 0., -w_new, w_new)
                all_lons[pending], all_lats[pending], all_z[pending] = new_lons, new_lats, np.abs(raw_end_z)
                all_u[pending], all_v[pending], all_w[pending] = u_new, v_new, w_new
                clocks[pending] = np.minimum(interval, clocks[pending] + step)
                survivors[pending] &= alive
                pending = pending[survivors[pending] & (clocks[pending] < interval)]
                grid.particle_steps += len(alive)
            grid.integration_steps += 1
        lons, lats, z = all_lons[survivors], all_lats[survivors], all_z[survivors]
        u_turb, v_turb, w_turb = all_u[survivors], all_v[survivors], all_w[survivors]
        elapsed = min(duration, elapsed + interval)
        if elapsed / duration >= next_progress:
            print(f"  {elapsed / duration:.0%} complete; {len(z)} particles remain")
            next_progress += 0.1
    print(f"Footprint complete ({grid.integration_steps} transport substeps)")
    return grid
