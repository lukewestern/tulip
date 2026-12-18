"""Meteorological data caching and interpolation for atmospheric transport."""

import numpy as np
import pandas as pd
import xarray as xr
import os
from collections import OrderedDict
from .utils import degrees_to_metres, horizontal_gradients
from ._met_fields import IndexedField, PointVerticalVelocity


def open_met_file(filepath):
    """
    Open meteorological data file (NetCDF or Zarr)
    
    Tries to open as Zarr first (if .zarr file exists), otherwise falls back to NetCDF.
    
    Args:
        filepath: Path with or without extension. Will check for .zarr then .nc4
        
    Returns:
        xarray.Dataset
    """
    # If filepath has .nc4 extension, check if .zarr equivalent exists
    if filepath.endswith('.nc4'):
        zarr_path = filepath.replace('.nc4', '.zarr')
        if os.path.exists(zarr_path):
            return xr.open_zarr(zarr_path)
        elif os.path.exists(filepath):
            return xr.open_dataset(filepath)
        else:
            raise FileNotFoundError(f"Neither {zarr_path} nor {filepath} found")
    
    # If filepath already has .zarr extension
    elif filepath.endswith('.zarr'):
        if os.path.exists(filepath):
            return xr.open_zarr(filepath)
        else:
            raise FileNotFoundError(f"Zarr store {filepath} not found")
    
    # No extension - try .zarr first, then .nc4
    else:
        zarr_path = filepath + '.zarr'
        nc4_path = filepath + '.nc4'
        if os.path.exists(zarr_path):
            return xr.open_zarr(zarr_path)
        elif os.path.exists(nc4_path):
            return xr.open_dataset(nc4_path)
        else:
            raise FileNotFoundError(f"Neither {zarr_path} nor {nc4_path} found")


class MetDataCache:
    """
    Meteorological data cache 
    """
    
    def __init__(self, met_dir, wind_fn_prefix, pblh_fn_prefix, 
                 lat_min, lat_max, lon_min, lon_max, R_gas=287.05,
                 max_cached_days=3):
        self.met_dir = met_dir
        self.wind_fn_prefix = wind_fn_prefix
        self.pblh_fn_prefix = pblh_fn_prefix
        self.lat_min, self.lat_max = lat_min, lat_max
        self.lon_min, self.lon_max = lon_min, lon_max
        self.R_gas = R_gas
        if max_cached_days is not None and (
                not isinstance(max_cached_days, (int, np.integer)) or max_cached_days < 3):
            raise ValueError("max_cached_days must be at least 3, or None")
        self.max_cached_days = max_cached_days
        
        # Caching structures
        # Keep the current and adjacent days without retaining every day of
        # a long integration. The caller holds references to active data.
        self.data_cache = OrderedDict()
        self.coordinate_cache = None
        self.current_date = None
        self.current_data = None
        
        # Pre-computed interpolation cache (not used with new dual-time approach)
        self.interp_cache = {
            'last_timestamp': None,
            'idx1': None,
            'idx2': None, 
            'weight1': None,
            'weight2': None
        }
        
    def _load_data_for_date(self, date_str):
        """Load and pre-process data for maximum speed
        
        Handles both MERRA-2 (single file per day) and GEOS-FP (multiple timestamped files per day)
        """
        if date_str in self.data_cache:
            self.data_cache.move_to_end(date_str)
            return self.data_cache[date_str]
        
        # Check if this is GEOS-FP (timestamped files) or MERRA-2 (single file)
        if "GEOS.fp" in self.wind_fn_prefix:
            is_geosfp = True
        else:
            is_geosfp = False
        
        if is_geosfp:
            # GEOS-FP: Load multiple timestamped files and concatenate
            ds_met_list = []
            ds_surf_list = []
            
            # 3D files: 3-hourly (00, 03, 06, 09, 12, 15, 18, 21 UTC)
            for hour in ['0000', '0300', '0600', '0900', '1200', '1500', '1800', '2100']:
                wind_file = f"{self.met_dir}/{self.wind_fn_prefix}{date_str}_{hour}.V01.nc4"
                try:
                    ds = open_met_file(wind_file)
                    ds = ds.sel(lat=slice(self.lat_min, self.lat_max), 
                               lon=slice(self.lon_min, self.lon_max))
                    ds_met_list.append(ds)
                except FileNotFoundError:
                    print(f"Warning: Could not find {wind_file}")
            
            # 2D files: hourly on the half-hour (0030, 0130, ..., 2330 UTC)
            for hour in range(24):
                time_str = f"{hour:02d}30"
                pblh_file = f"{self.met_dir}/{self.pblh_fn_prefix}{date_str}_{time_str}.V01.nc4"
                try:
                    ds = open_met_file(pblh_file)
                    ds = ds.sel(lat=slice(self.lat_min, self.lat_max), 
                               lon=slice(self.lon_min, self.lon_max))
                    ds_surf_list.append(ds)
                except FileNotFoundError:
                    print(f"Warning: Could not find {pblh_file}")
            
            if not ds_met_list or not ds_surf_list:
                raise FileNotFoundError(f"Could not find GEOS-FP data for {date_str}")
            
            # Concatenate along time dimension
            ds_met = xr.concat(ds_met_list, dim='time')
            ds_surf = xr.concat(ds_surf_list, dim='time')
            
        else:
            # MERRA-2: Single file per day
            wind_file = f"{self.met_dir}/{self.wind_fn_prefix}{date_str}.nc4"
            pblh_file = f"{self.met_dir}/{self.pblh_fn_prefix}{date_str}.nc4"
            
            try:
                ds_met = open_met_file(wind_file)
                ds_surf = open_met_file(pblh_file)
            except FileNotFoundError as e:
                raise FileNotFoundError(f"Could not find meteorological data for {date_str}: {e}")
            
            # Trim to domain
            ds_met = ds_met.sel(lat=slice(self.lat_min, self.lat_max), 
                               lon=slice(self.lon_min, self.lon_max))
            ds_surf = ds_surf.sel(lat=slice(self.lat_min, self.lat_max), 
                                 lon=slice(self.lon_min, self.lon_max))
        
        # Set up coordinates once
        if self.coordinate_cache is None:
            lon1d = ds_met['lon'].values.astype(np.float32)
            lat1d = ds_met['lat'].values.astype(np.float32)
            # Nv coordinates are hybrid model-layer labels, not hPa.
            lev1d = ds_met['lev'].values.copy()
            lon2d, lat2d = np.meshgrid(lon1d, lat1d)
            
            x, y = degrees_to_metres(lon2d, lat2d)
            x1d = x[0, :]
            y1d = y[:, 0]
            
            self.coordinate_cache = {'x1d': x1d, 'y1d': y1d, 'lev1d': lev1d,
                                     'lon2d':lon2d, 'lat2d':lat2d}
        
        # CRITICAL OPTIMIZATION: Convert everything to NumPy arrays immediately
        # CRITICAL FIX: Store SEPARATE time arrays for 3D and 2D data!
        # GEOS-FP 3D data: instantaneous at 00, 03, 06, 09, 12, 15, 18, 21 UTC
        # GEOS-FP 2D data: time-averaged, centered at 00:30, 01:30, ..., 23:30 UTC
        times_3d = ds_met.time.values
        times_2d = ds_surf.time.values
        times_3d_ns = times_3d.astype('datetime64[ns]').astype(np.int64)
        times_2d_ns = times_2d.astype('datetime64[ns]').astype(np.int64)
        
        # Pre-allocate data structures
        n_times_3d, n_lev, n_y, n_x = ds_met['U'].shape
        n_times_2d = ds_surf['PBLH'].shape[0]
        
        # Extract all data as numpy arrays
        # 3D data (uses times_3d)
        u_data = ds_met['U'].values.astype(np.float32)
        v_data = ds_met['V'].values.astype(np.float32)
        omega_data = ds_met['OMEGA'].values.astype(np.float32)
        T_data = ds_met['T'].values.astype(np.float32)
        ps_data = ds_met['PS'].values.astype(np.float32)
        phis_data = ds_met['PHIS'].values.astype(np.float32)
        H_data = ds_met['H'].values.astype(np.float32)
        PL_data = ds_met['PL'].values.astype(np.float32)
        
        # 2D surface data (uses times_2d - DIFFERENT TIME GRID!)
        pblh_data = ds_surf['PBLH'].values.astype(np.float32)
        ustar_data = ds_surf['USTAR'].values.astype(np.float32)
        heatflux_data = ds_surf['HFLUX'].values.astype(np.float32)
        sourfaceroughness_data = ds_surf['Z0M'].values.astype(np.float32)
        Ts_data = ds_surf['TLML'].values.astype(np.float32)
        
        # Cache the optimized data with SEPARATE time arrays
        self.data_cache[date_str] = {
            'u_data': u_data,
            'v_data': v_data,
            'omega_data': omega_data,
            'H_data': H_data,
            'PL_data': PL_data,
            'T_data': T_data,
            'Ts_data': Ts_data,
            'ps_data': ps_data,
            'pblh_data': pblh_data,
            'phis_data': phis_data,
            'ustar_data': ustar_data,  
            'heatflux_data': heatflux_data,
            'sourfaceroughness_data': sourfaceroughness_data,
            'times_3d': times_3d,
            'times_3d_ns': times_3d_ns,
            'times_2d': times_2d,
            'times_2d_ns': times_2d_ns,
            'n_times_3d': n_times_3d,
            'n_times_2d': n_times_2d
        }
        
        # Close datasets
        ds_met.close()
        ds_surf.close()

        if self.max_cached_days is not None:
            while len(self.data_cache) > self.max_cached_days:
                self.data_cache.popitem(last=False)
        
        return self.data_cache[date_str]
    
    def get_particle_data(self, target_time):
        """Prepare indexed 3D fields for the transport loop."""
        return self.get_interpolated_data(target_time, indexed=True)

    def get_interpolated_data(self, target_time, indexed=False):
        """
        Temporal interpolation using pre-computed indices and weights
        """
        
        # Get date and load data if needed
        target_dt = pd.to_datetime(target_time)
        date_str = target_dt.strftime('%Y%m%d')
        
        if self.current_date != date_str:
            self.current_data = self._load_data_for_date(date_str)
            self.current_date = date_str
            self.interp_cache['last_timestamp'] = None
        
        data = self.current_data
        target_timestamp = np.datetime64(target_time)
        target_ns = target_timestamp.astype('datetime64[ns]').astype(np.int64)
        
        # Check if we need adjacent day's data for interpolation
        # CRITICAL FIX: For backward simulations, need PREVIOUS day when before midnight
        needs_next_day_3d = target_ns > data['times_3d_ns'][-1]
        needs_next_day_2d = target_ns > data['times_2d_ns'][-1]
        needs_prev_day_3d = target_ns < data['times_3d_ns'][0]
        needs_prev_day_2d = target_ns < data['times_2d_ns'][0]
        
        # Load next day if needed (for forward interpolation beyond end of current day)
        if needs_next_day_3d or needs_next_day_2d:
            next_dt = target_dt + pd.Timedelta(days=1)
            next_date_str = next_dt.strftime('%Y%m%d')
            try:
                next_data = self._load_data_for_date(next_date_str)
            except FileNotFoundError as e:
                print(f"⚠️ Warning: Could not load next day {next_date_str} for cross-day interpolation: {e}")
                next_data = None
        else:
            next_data = None
        
        # Load previous day if needed (for backward interpolation before start of current day)
        if needs_prev_day_3d or needs_prev_day_2d:
            prev_dt = target_dt - pd.Timedelta(days=1)
            prev_date_str = prev_dt.strftime('%Y%m%d')
            try:
                prev_data = self._load_data_for_date(prev_date_str)
            except FileNotFoundError as e:
                print(f"⚠️ Warning: Could not load previous day {prev_date_str} for cross-day interpolation: {e}")
                prev_data = None
        else:
            prev_data = None
        
        # Helper function to compute interpolation weights with cross-day support
        def get_interp_weights(times_ns, target_ns, n_times, next_times_ns=None, prev_times_ns=None):
            """Get interpolation indices and weights using searchsorted (faster)
            
            Returns: (idx1, idx2, weight1, weight2, exact_match, cross_day_forward, cross_day_backward)
            """
            # Check if target is before first time and we need previous day
            if target_ns < times_ns[0]:
                if prev_times_ns is not None and len(prev_times_ns) > 0:
                    # Cross-day BACKWARD interpolation between last time of prev day and first time of current day
                    t1_ns = prev_times_ns[-1]  # e.g., 21:00 on Jan 6
                    t2_ns = times_ns[0]         # e.g., 00:00 on Jan 7
                    dt_total = t2_ns - t1_ns
                    dt_target = target_ns - t1_ns
                    weight2 = dt_target / dt_total
                    weight1 = 1.0 - weight2
                    return -1, 0, weight1, weight2, False, False, True  # cross_day_backward=True
                else:
                    # No previous day data - use first time
                    return 0, None, 1.0, 0.0, True, False, False
            
            # Check if target is after last time and we need next day
            if target_ns > times_ns[-1]:
                if next_times_ns is not None and len(next_times_ns) > 0:
                    # Cross-day FORWARD interpolation between last time of current day and first time of next day
                    t1_ns = times_ns[-1]
                    t2_ns = next_times_ns[0]
                    dt_total = t2_ns - t1_ns
                    dt_target = target_ns - t1_ns
                    weight2 = dt_target / dt_total
                    weight1 = 1.0 - weight2
                    return n_times - 1, 0, weight1, weight2, False, True, False  # cross_day_forward=True
                else:
                    # No next day data - use last time
                    return n_times - 1, None, 1.0, 0.0, True, False, False
            
            # Use searchsorted for O(log n) lookup
            idx2 = np.searchsorted(times_ns, target_ns)
            
            # Check for exact match (need to check idx2-1 and idx2 since searchsorted might return either)
            if idx2 < len(times_ns) and times_ns[idx2] == target_ns:
                return idx2, None, 1.0, 0.0, True, False, False
            if idx2 > 0 and times_ns[idx2 - 1] == target_ns:
                return idx2 - 1, None, 1.0, 0.0, True, False, False
            
            # Normal bracketing within same day
            idx1 = idx2 - 1
            t1_ns = times_ns[idx1]
            t2_ns = times_ns[idx2]
            dt_total = t2_ns - t1_ns
            dt_target = target_ns - t1_ns
            weight2 = dt_target / dt_total
            weight1 = 1.0 - weight2
            
            return int(idx1), int(idx2), weight1, weight2, False, False, False
        
        # Interpolate 3D data with cross-day support
        next_times_3d_ns = next_data['times_3d_ns'] if (next_data and needs_next_day_3d) else None
        prev_times_3d_ns = prev_data['times_3d_ns'] if (prev_data and needs_prev_day_3d) else None
        idx1_3d, idx2_3d, w1_3d, w2_3d, exact_3d, cross_day_fwd_3d, cross_day_bwd_3d = get_interp_weights(
            data['times_3d_ns'], target_ns, data['n_times_3d'], next_times_3d_ns, prev_times_3d_ns)
        
        if exact_3d:
            source1, source2 = data, None
        elif cross_day_fwd_3d and next_data is not None:
            source1, source2 = data, next_data
        elif cross_day_bwd_3d and prev_data is not None:
            source1, source2 = prev_data, data
        else:
            source1, source2 = data, data

        def interpolate(key):
            a = source1[key][idx1_3d]
            if source2 is None:
                getter = lambda ix: a[ix]
            else:
                b = source2[key][idx2_3d]
                getter = lambda ix: w1_3d * a[ix] + w2_3d * b[ix]
            # Heights are repeatedly searched by the transport integrator.
            # Keeping this one field dense avoids repeating its interpolation.
            if indexed and a.ndim == 3 and key != 'H_data':
                return IndexedField(a.shape, getter, cache_columns=True)
            return np.asarray(getter(tuple(slice(None) for _ in a.shape)), dtype=np.float32)

        u_interp, v_interp, omega_interp, T_interp, phis_interp, H_interp, PL_interp = (
            interpolate(key) for key in
            ('u_data', 'v_data', 'omega_data', 'T_data', 'phis_data', 'H_data', 'PL_data'))

        def tendency(key):
            if cross_day_fwd_3d and next_data is not None:
                a, b = data[key][idx1_3d], next_data[key][idx2_3d]
                seconds = (next_data['times_3d_ns'][idx2_3d] - data['times_3d_ns'][idx1_3d]) / 1e9
            elif cross_day_bwd_3d and prev_data is not None:
                a, b = prev_data[key][-1], data[key][idx2_3d]
                seconds = (data['times_3d_ns'][idx2_3d] - prev_data['times_3d_ns'][-1]) / 1e9
            elif data['n_times_3d'] > 1:
                if exact_3d:
                    left = min(idx1_3d, data['n_times_3d'] - 2)
                    right = left + 1
                else:
                    left, right = idx1_3d, idx2_3d
                a, b = data[key][left], data[key][right]
                seconds = (data['times_3d_ns'][right] - data['times_3d_ns'][left]) / 1e9
                # The missing-adjacent-day fallback holds fields constant.
                if target_ns < data['times_3d_ns'][0] or target_ns > data['times_3d_ns'][-1]:
                    return np.zeros_like(a)
            else:
                return np.zeros_like(data[key][0])
            if indexed and key == 'PL_data':
                return IndexedField(a.shape, lambda ix: (b[ix] - a[ix]) / seconds,
                                    dtype=np.result_type(a, seconds),
                                    cache_columns=True)
            return (b - a) / seconds

        self._height_tendency = tendency('H_data') - tendency('phis_data')[None, :, :] / 9.81
        self._pressure_tendency = tendency('PL_data')

        # Interpolate 2D surface data on its separate hourly grid.
        next_times_2d_ns = next_data['times_2d_ns'] if (next_data and needs_next_day_2d) else None
        prev_times_2d_ns = prev_data['times_2d_ns'] if (prev_data and needs_prev_day_2d) else None
        idx1_2d, idx2_2d, w1_2d, w2_2d, exact_2d, cross_day_fwd_2d, cross_day_bwd_2d = get_interp_weights(
            data['times_2d_ns'], target_ns, data['n_times_2d'], next_times_2d_ns, prev_times_2d_ns)
        
        if exact_2d:
            pblh_interp = data['pblh_data'][idx1_2d].astype(np.float32)
            ustar_interp = data['ustar_data'][idx1_2d].astype(np.float32)
            Ts_interp = data['Ts_data'][idx1_2d].astype(np.float32)
            heatflux_interp = data['heatflux_data'][idx1_2d].astype(np.float32)
            sourfaceroughness_interp = data['sourfaceroughness_data'][idx1_2d].astype(np.float32)
        elif cross_day_fwd_2d and next_data is not None:
            # Cross-day FORWARD interpolation for 2D data
            pblh_interp = (w1_2d * data['pblh_data'][idx1_2d] + w2_2d * next_data['pblh_data'][idx2_2d]).astype(np.float32)
            ustar_interp = (w1_2d * data['ustar_data'][idx1_2d] + w2_2d * next_data['ustar_data'][idx2_2d]).astype(np.float32)
            Ts_interp = (w1_2d * data['Ts_data'][idx1_2d] + w2_2d * next_data['Ts_data'][idx2_2d]).astype(np.float32)
            heatflux_interp = (w1_2d * data['heatflux_data'][idx1_2d] + w2_2d * next_data['heatflux_data'][idx2_2d]).astype(np.float32)
            sourfaceroughness_interp = (w1_2d * data['sourfaceroughness_data'][idx1_2d] + w2_2d * next_data['sourfaceroughness_data'][idx2_2d]).astype(np.float32)
        elif cross_day_bwd_2d and prev_data is not None:
            # Cross-day BACKWARD interpolation for 2D data
            pblh_interp = (w1_2d * prev_data['pblh_data'][-1] + w2_2d * data['pblh_data'][idx2_2d]).astype(np.float32)
            ustar_interp = (w1_2d * prev_data['ustar_data'][-1] + w2_2d * data['ustar_data'][idx2_2d]).astype(np.float32)
            Ts_interp = (w1_2d * prev_data['Ts_data'][-1] + w2_2d * data['Ts_data'][idx2_2d]).astype(np.float32)
            heatflux_interp = (w1_2d * prev_data['heatflux_data'][-1] + w2_2d * data['heatflux_data'][idx2_2d]).astype(np.float32)
            sourfaceroughness_interp = (w1_2d * prev_data['sourfaceroughness_data'][-1] + w2_2d * data['sourfaceroughness_data'][idx2_2d]).astype(np.float32)
        else:
            # Normal same-day interpolation for 2D data
            pblh_interp = (w1_2d * data['pblh_data'][idx1_2d] + w2_2d * data['pblh_data'][idx2_2d]).astype(np.float32)
            ustar_interp = (w1_2d * data['ustar_data'][idx1_2d] + w2_2d * data['ustar_data'][idx2_2d]).astype(np.float32)
            Ts_interp = (w1_2d * data['Ts_data'][idx1_2d] + w2_2d * data['Ts_data'][idx2_2d]).astype(np.float32)
            heatflux_interp = (w1_2d * data['heatflux_data'][idx1_2d] + w2_2d * data['heatflux_data'][idx2_2d]).astype(np.float32)
            sourfaceroughness_interp = (w1_2d * data['sourfaceroughness_data'][idx1_2d] + w2_2d * data['sourfaceroughness_data'][idx2_2d]).astype(np.float32)
                    
        # NumPy-only fast path (avoid per-timestep xarray object construction)
        height_3d = H_interp - phis_interp[np.newaxis, :, :] / 9.81
        if indexed:
            rho_3d = IndexedField(PL_interp.shape,
                                  lambda ix: PL_interp[ix] / (self.R_gas * T_interp[ix]),
                                  cache_columns=True)
        else:
            rho_3d = (PL_interp / (self.R_gas * T_interp)).astype(np.float32)

        return (
            u_interp,
            v_interp,
            omega_interp,
            T_interp,
            height_3d.astype(np.float32),
            PL_interp,
            rho_3d,
            pblh_interp,
            ustar_interp,
            Ts_interp,
            heatflux_interp,
            sourfaceroughness_interp,
        )
    
    def get_vertical_velocity_sampler(self, target_time, met_data):
        """Evaluate the unchanged native-level chain rule only where sampled."""
        coords = self.coordinate_cache
        return PointVerticalVelocity(met_data, self._height_tendency, self._pressure_tendency,
                                     coords['lat2d'][:, 0], coords['lon2d'][0, :])

    def get_vertical_velocity(self, target_time, met_data=None):
        """Convert pressure velocity to mean velocity in metres AGL per second.

        Chain rule on the native hybrid levels:
          Dz/Dt = z_t + u*z_x + v*z_y
                  + z_p*(omega - p_t - u*p_x - v*p_y).
        All derivatives on the right are at fixed model level. This includes
        moving isobars and terrain, rather than assuming w=-omega/(rho*g).
        Call immediately after get_interpolated_data when supplying met_data.
        """
        fields = self.get_interpolated_data(target_time) if met_data is None else met_data
        u, v, omega, _, height, pressure = fields[:6]
        k = np.arange(len(height))
        km, kp = np.maximum(k - 1, 0), np.minimum(k + 1, len(k) - 1)
        dp = pressure[kp].astype(float) - pressure[km]
        zp = np.divide(height[kp].astype(float) - height[km], dp,
                       out=np.zeros_like(dp), where=np.abs(dp) > 1e-8)
        coords = self.coordinate_cache
        lat, lon = coords['lat2d'][:, 0], coords['lon2d'][0, :]
        zx, zy = horizontal_gradients(height, lat, lon)
        px, py = horizontal_gradients(pressure, lat, lon)
        return (self._height_tendency + u * zx + v * zy
                + zp * (omega - self._pressure_tendency - u * px - v * py))

    def clear_cache(self):
        """Clear all caches"""
        self.data_cache.clear()
        self.current_data = None
        self.current_date = None
        self.interp_cache['last_timestamp'] = None
        print("Meteorological data cache cleared")
