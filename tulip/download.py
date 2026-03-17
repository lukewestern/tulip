"""
Meteorological data download functionality for TULIP LPDM

Downloads MERRA-2 or GEOS-FP meteorological data from NASA Earthdata with:
- NASA Earthdata .netrc authentication
- Domain subsetting to reduce file sizes
- Automatic retry logic
- Optional parallel downloads for GEOS-FP
"""

import requests
import os
import netrc
from datetime import datetime, timedelta
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

try:
    import xarray as xr
    HAS_XARRAY = True
except ImportError:
    HAS_XARRAY = False


# ============================================================================
# Authentication
# ============================================================================

def get_netrc_auth():
    """
    Get NASA Earthdata authentication from .netrc file
    
    Returns:
        tuple: (username, password) or (None, None) if authentication fails
    """
    try:
        netrc_auth = netrc.netrc()
        auth_info = netrc_auth.authenticators('urs.earthdata.nasa.gov')
        if auth_info:
            username, _, password = auth_info
            print(f"✅ Found NASA Earthdata credentials for: {username}")
            return username, password
        else:
            print("❌ No NASA Earthdata credentials found in .netrc")
            print("   Add credentials with: echo 'machine urs.earthdata.nasa.gov login YOUR_USER password YOUR_PASS' >> ~/.netrc")
            return None, None
    except Exception as e:
        print(f"❌ Error reading .netrc: {e}")
        return None, None


# ============================================================================
# Common Download Functions
# ============================================================================

def download_file_with_auth(session, url, output_path, max_retries=3):
    """
    Download a single file with authentication and retry logic
    
    Args:
        session: requests.Session object with authentication
        url: URL to download from
        output_path: Local path to save file
        max_retries: Maximum number of download attempts
        
    Returns:
        bool: True if download succeeded, False otherwise
    """
    for attempt in range(max_retries):
        try:
            print(f"  📥 Downloading {os.path.basename(output_path)} (attempt {attempt + 1})...")
            
            response = session.get(url, stream=True, timeout=300)
            
            # Check for authentication issues
            if response.status_code == 401:
                print(f"  ❌ Authentication failed (401)")
                return False
            elif response.status_code == 403:
                print(f"  ❌ Access forbidden (403)")
                return False
            elif response.status_code != 200:
                print(f"  ❌ HTTP {response.status_code}")
                if attempt < max_retries - 1:
                    print(f"  ⏳ Retrying in 5 seconds...")
                    time.sleep(5)
                    continue
                return False
            
            # Download with progress
            downloaded = 0
            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024*1024):  # 1MB chunks
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
            
            print(f"  ✅ Downloaded: {os.path.basename(output_path)}")
            return True
            
        except Exception as e:
            print(f"  ❌ Download error: {e}")
            if attempt < max_retries - 1:
                print(f"  ⏳ Retrying in {(attempt + 1) * 5} seconds...")
                time.sleep((attempt + 1) * 5)
            else:
                print(f"  ❌ Failed after {max_retries} attempts")
                return False
    
    return False


def subset_file(filepath, variables, lat_bounds, lon_bounds, convert_to_zarr=False):
    """
    Subset netCDF file to reduce size (only specified domain and variables)
    Optionally convert to Zarr format for faster regional access
    
    Args:
        filepath: Path to netCDF file
        variables: List of variable names to keep
        lat_bounds: Tuple (lat_min, lat_max)
        lon_bounds: Tuple (lon_min, lon_max)
        convert_to_zarr: If True, save as Zarr instead of NetCDF
    """
    if not HAS_XARRAY:
        print(f"    ⚠️ xarray not available - skipping subsetting")
        return
        
    try:
        print(f"    📦 Subsetting {os.path.basename(filepath)}...")
        
        # Open file
        ds = xr.open_dataset(filepath)
        
        # Check which variables exist
        available_vars = [v for v in variables if v in ds.variables]
        if not available_vars:
            print(f"    ⚠️ No requested variables found in file")
            ds.close()
            return
        
        # Subset
        ds_subset = ds[available_vars].sel(
            lat=slice(lat_bounds[0], lat_bounds[1]),
            lon=slice(lon_bounds[0], lon_bounds[1])
        )
        
        if convert_to_zarr:
            # Convert to Zarr with optimal chunking for regional access
            zarr_path = filepath.replace('.nc4', '.zarr')
            
            # Define chunks optimized for regional spatial reads
            # Keep time and vertical together, chunk spatially
            chunks = {
                'time': -1 if 'time' in ds_subset.dims else None,
                'lev': -1 if 'lev' in ds_subset.dims else None,
                'lat': 60 if 'lat' in ds_subset.dims else None,
                'lon': 100 if 'lon' in ds_subset.dims else None,
            }
            chunks = {k: v for k, v in chunks.items() if v is not None}
            
            # Create compression encoding for all variables
            # Use Zarr v3 codecs API
            from zarr.codecs import BloscCodec
            compressor = BloscCodec(cname='zstd', clevel=4, shuffle='shuffle')
            
            encoding = {}
            for var in available_vars:
                encoding[var] = {'compressor': compressor}
            
            # Rechunk and save to Zarr with compression
            ds_rechunked = ds_subset.chunk(chunks)
            ds_rechunked.to_zarr(zarr_path, mode='w', consolidated=True, encoding=encoding)
            
            # Get sizes
            original_size = os.path.getsize(filepath) / 1024 / 1024  # MB
            
            # Calculate zarr size (sum all files in zarr directory)
            zarr_size = sum(
                os.path.getsize(os.path.join(dirpath, filename))
                for dirpath, dirnames, filenames in os.walk(zarr_path)
                for filename in filenames
            ) / 1024 / 1024
            
            # Clean up
            ds.close()
            ds_subset.close()
            os.remove(filepath)  # Remove original NetCDF
            
            print(f"    📦 Converted to Zarr: {original_size:.1f}MB → {zarr_size:.1f}MB ({zarr_size/original_size*100:.1f}%)")
            
        else:
            # Save as compressed NetCDF
            # Create compression encoding for all variables
            encoding = {var: {'zlib': True, 'complevel': 4} for var in available_vars}
            
            # Save subset with compression (overwrite original)
            temp_path = filepath + '.subset'
            ds_subset.to_netcdf(temp_path, encoding=encoding)
            
            # Get file sizes
            original_size = os.path.getsize(filepath) / 1024 / 1024  # MB
            subset_size = os.path.getsize(temp_path) / 1024 / 1024   # MB
            
            # Replace original with subset
            ds.close()
            ds_subset.close()
            os.replace(temp_path, filepath)
            
            print(f"    ✂️ Reduced from {original_size:.1f}MB to {subset_size:.1f}MB ({subset_size/original_size*100:.1f}%)")
        
    except Exception as e:
        print(f"    ⚠️ Subsetting failed: {e}")


def output_exists_in_any_format(netcdf_path):
    """
    Check whether output already exists as NetCDF or Zarr.

    Args:
        netcdf_path: Expected .nc4 file path

    Returns:
        tuple: (exists: bool, format_name: str or None, existing_path: str or None)
    """
    if os.path.exists(netcdf_path):
        return True, 'NetCDF', netcdf_path

    zarr_path = netcdf_path.replace('.nc4', '.zarr')
    if os.path.exists(zarr_path):
        return True, 'Zarr', zarr_path

    return False, None, None


# ============================================================================
# MERRA-2 Downloader
# ============================================================================

def download_merra2(start_date, end_date, lat_bounds, lon_bounds, output_dir, verbose=True, convert_to_zarr=False):
    """
    Download MERRA-2 data with only variables used in LPDM
    
    Collections:
    - M2I3NVASM: 3-hourly 3D atmospheric state (U, V, OMEGA, T, PS, H, PHIS, PL)
    - M2T1NXFLX: Hourly 2D surface fluxes (PBLH, USTAR, HFLUX, Z0M, TLML)
    
    Args:
        start_date: datetime object for start date
        end_date: datetime object for end date
        lat_bounds: Tuple (lat_min, lat_max)
        lon_bounds: Tuple (lon_min, lon_max)
        output_dir: Directory to save downloaded files
        verbose: Whether to print progress messages
        convert_to_zarr: If True, convert to Zarr format (recommended for global data)
        
    Returns:
        bool: True if all downloads succeeded, False otherwise
    """
    
    # Get credentials
    username, password = get_netrc_auth()
    if not username:
        return False
    
    # Create authenticated session
    session = requests.Session()
    session.auth = (username, password)
    
    # Base URLs for MERRA-2 collections
    base_urls = {
        '3d': 'https://goldsmr5.gesdisc.eosdis.nasa.gov/data/MERRA2/M2I3NVASM.5.12.4',
        '2d_flx': 'https://goldsmr4.gesdisc.eosdis.nasa.gov/data/MERRA2/M2T1NXFLX.5.12.4'
    }
    
    # File patterns
    file_patterns = {
        '3d': 'MERRA2_400.inst3_3d_asm_Nv.{}.nc4',
        '2d_flx': 'MERRA2_400.tavg1_2d_flx_Nx.{}.nc4'
    }
    
    # Variables actually used in LPDM
    variables_to_download = {
        '3d': ['U', 'V', 'OMEGA', 'T', 'PS', 'H', 'PHIS', 'PL'],
        '2d_flx': ['PBLH', 'USTAR', 'HFLUX', 'Z0M', 'TLML']
    }
    
    os.makedirs(output_dir, exist_ok=True)
    
    current_date = start_date
    success_count = 0
    total_count = 0
    
    if verbose:
        print(f"\n🛰️ Downloading MERRA-2 data from {start_date.date()} to {end_date.date()}")
        print(f"📁 Output directory: {output_dir}")
        print(f"🌍 Domain: lat={lat_bounds}, lon={lon_bounds}\n")
    
    while current_date <= end_date:
        yyyymmdd = current_date.strftime("%Y%m%d")
        yyyy, mm = current_date.strftime("%Y"), current_date.strftime("%m")
        
        if verbose:
            print(f"📅 {yyyymmdd}")
        
        # Download both file types
        for file_type, base_url in base_urls.items():
            filename = file_patterns[file_type].format(yyyymmdd)
            url = f"{base_url}/{yyyy}/{mm}/{filename}"
            output_path = os.path.join(output_dir, filename)

            exists, fmt, _ = output_exists_in_any_format(output_path)
            if exists:
                if verbose:
                    print(f"  ⏭️ Skipping {file_type} ({fmt} exists)")
                continue
                
            total_count += 1
            if verbose:
                collection_name = {
                    '3d': '🌪️ 3D atmospheric state',
                    '2d_flx': '🎯 Surface turbulence'
                }[file_type]
                print(f"  {collection_name}")
            
            # Try MERRA2_400 first, then MERRA2_401
            success = False
            for stream_number in ['400', '401']:
                # Update filename and URL for this stream
                alt_filename = filename.replace('400', stream_number)
                alt_url = f"{base_url}/{yyyy}/{mm}/{alt_filename}"
                alt_output_path = os.path.join(output_dir, alt_filename)
                
                # Check if alternative already exists
                alt_exists, _, _ = output_exists_in_any_format(alt_output_path)
                if stream_number != '400' and alt_exists:
                    if verbose:
                        print(f"  ⏭️ Found existing {alt_filename}")
                    success = True
                    output_path = alt_output_path
                    break
                
                if download_file_with_auth(session, alt_url, alt_output_path):
                    success = True
                    output_path = alt_output_path
                    break
                elif stream_number == '400' and verbose:
                    # Only show trying message after first attempt fails
                    print(f"  🔄 Trying stream 401...")
            
            if success:
                success_count += 1
                subset_file(output_path, variables_to_download[file_type], lat_bounds, lon_bounds, convert_to_zarr)
            else:
                if verbose:
                    print(f"  ❌ Failed to download {filename} (tried streams 400 and 401)")
        
        current_date += timedelta(days=1)
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"📊 MERRA-2 Summary: {success_count}/{total_count} files downloaded")
        if success_count == total_count:
            print("✅ All downloads completed successfully!")
        else:
            print("⚠️ Some downloads failed")
        print(f"{'='*60}\n")
    
    return success_count == total_count


# ============================================================================
# GEOS-FP Downloader
# ============================================================================

# GEOS-FP collections - multiple sources to try
GEOSFP_COLLECTIONS = {
    '3d': [
        'https://portal.nccs.nasa.gov/datashare/gmao/geos-fp/das',
        'https://goldsmr5.gesdisc.eosdis.nasa.gov/data/GEOS5/GEOS_FP_3DASM.5.12.4',
    ],
    '2d_flx': [
        'https://portal.nccs.nasa.gov/datashare/gmao/geos-fp/das',
        'https://goldsmr4.gesdisc.eosdis.nasa.gov/data/GEOS5/GEOS_FP_TAVG1_2D_FLX_Nx.5.12.4',
    ]
}


def build_geosfp_urls(product_key, date_obj, hour):
    """
    Build candidate URLs for GEOS-FP product
    
    Args:
        product_key: '3d' or '2d_flx'
        date_obj: datetime object
        hour: Hour string (e.g., '00', '03')
        
    Returns:
        tuple: (list of candidate URLs, filename)
    """
    yyyy = date_obj.strftime('%Y')
    mm = date_obj.strftime('%m')
    dd = date_obj.strftime('%d')
    yyyymmdd = date_obj.strftime('%Y%m%d')
    
    # Determine filename based on product type
    if product_key == '3d':
        filename = f"GEOS.fp.asm.inst3_3d_asm_Nv.{yyyymmdd}_{hour}00.V01.nc4"
    else:
        filename = f"GEOS.fp.asm.tavg1_2d_flx_Nx.{yyyymmdd}_{hour}30.V01.nc4"
    
    candidates = []
    for base in GEOSFP_COLLECTIONS[product_key]:
        if 'nccs.nasa.gov/datashare' in base:
            candidates.append(f"{base}/Y{yyyy}/M{mm}/D{dd}/{filename}")
        else:
            candidates.append(f"{base}/{yyyy}/{mm}/{filename}")
            candidates.append(f"{base}/{yyyy}/{mm}/{dd}/{filename}")
    
    return candidates, filename


def resolve_and_download(session, product_key, date_obj, hour, output_dir, 
                        variables_to_subset, lat_bounds, lon_bounds, convert_to_zarr=False, verbose=True):
    """
    Try multiple candidate URLs and download the first that succeeds
    
    Args:
        session: requests.Session with authentication
        product_key: '3d' or '2d_flx'
        date_obj: datetime object
        hour: Hour string
        output_dir: Output directory
        variables_to_subset: List of variables to keep
        lat_bounds: Tuple (lat_min, lat_max)
        lon_bounds: Tuple (lon_min, lon_max)
        convert_to_zarr: If True, convert to Zarr format
        verbose: Whether to print messages
        
    Returns:
        bool: True if download succeeded
    """
    urls, filename = build_geosfp_urls(product_key, date_obj, hour)
    output_path = os.path.join(output_dir, filename)
    
    exists, fmt, _ = output_exists_in_any_format(output_path)
    if exists:
        if verbose:
            print(f"  ⏭️ Skipping {hour} ({fmt} exists)")
        return True

    # Try candidates in order
    for url in urls:
        try:
            head = session.head(url, allow_redirects=True, timeout=30)
            if head.status_code == 200:
                if download_file_with_auth(session, url, output_path):
                    subset_file(output_path, variables_to_subset, lat_bounds, lon_bounds, convert_to_zarr)
                    return True
                return False
        except:
            pass
    
    if verbose:
        print(f"  ❌ No valid URL found for {hour}")
    return False


def download_geosfp(start_date, end_date, lat_bounds, lon_bounds, output_dir, verbose=True, convert_to_zarr=False):
    """
    Download GEOS-FP data with only variables used in LPDM
    
    Temporal resolution:
    - 3D atmospheric: 3-hourly (00, 03, 06, 09, 12, 15, 18, 21 UTC)
    - 2D fluxes: hourly
    
    Args:
        start_date: datetime object for start date
        end_date: datetime object for end date
        lat_bounds: Tuple (lat_min, lat_max)
        lon_bounds: Tuple (lon_min, lon_max)
        output_dir: Directory to save downloaded files
        verbose: Whether to print progress messages
        convert_to_zarr: If True, convert to Zarr format (recommended for global data)
        
    Returns:
        bool: True if all downloads succeeded, False otherwise
    """
    
    username, password = get_netrc_auth()
    if not username:
        return False

    session = requests.Session()
    session.auth = (username, password)
    session.headers.update({
        'User-Agent': 'tulip-lpdm-downloader/1.0',
        'Accept': 'application/x-netcdf,application/octet-stream,*/*'
    })

    variables_to_download = {
        '3d': ['U', 'V', 'OMEGA', 'T', 'PS', 'H', 'PHIS', 'PL'],
        '2d_flx': ['PBLH', 'USTAR', 'HFLUX', 'Z0M', 'TLML']
    }

    os.makedirs(output_dir, exist_ok=True)

    current_date = start_date
    success_count = 0
    total_count = 0
    
    if verbose:
        print(f"\n🛰️ Downloading GEOS-FP data from {start_date.date()} to {end_date.date()}")
        print(f"📁 Output directory: {output_dir}")
        print(f"🌍 Domain: lat={lat_bounds}, lon={lon_bounds}\n")

    while current_date <= end_date:
        yyyymmdd = current_date.strftime("%Y%m%d")
        if verbose:
            print(f"📅 {yyyymmdd}")

        hours_3d = ['00', '03', '06', '09', '12', '15', '18', '21']
        hours_2d = [f"{h:02d}" for h in range(24)]

        # Download 3D files
        if verbose:
            print(f"  🌪️ 3D atmospheric state (3-hourly)")
        for hour in hours_3d:
            total_count += 1
            if resolve_and_download(session, '3d', current_date, hour, output_dir, 
                                   variables_to_download['3d'], lat_bounds, lon_bounds, convert_to_zarr, verbose):
                success_count += 1

        # Download 2D flux files
        if verbose:
            print(f"  🎯 Surface turbulence (hourly)")
        for hour in hours_2d:
            total_count += 1
            if resolve_and_download(session, '2d_flx', current_date, hour, output_dir,
                                   variables_to_download['2d_flx'], lat_bounds, lon_bounds, convert_to_zarr, verbose):
                success_count += 1

        current_date += timedelta(days=1)

    if verbose:
        print(f"\n{'='*60}")
        print(f"📊 GEOS-FP Summary: {success_count}/{total_count} files downloaded")
        if success_count == total_count:
            print("✅ All downloads completed successfully!")
        else:
            print("⚠️ Some downloads failed")
        print(f"{'='*60}\n")
    
    return success_count == total_count


# ============================================================================
# GEOS-FP Parallel Downloader
# ============================================================================

class ProgressCounter:
    """Thread-safe progress counter for parallel downloads"""
    def __init__(self):
        self.lock = threading.Lock()
        self.success = 0
        self.total = 0
    
    def increment(self, success=True):
        with self.lock:
            self.total += 1
            if success:
                self.success += 1
    
    def get_counts(self):
        with self.lock:
            return self.success, self.total


def download_geosfp_single_day(date_obj, lat_bounds, lon_bounds, output_dir, 
                               username, password, progress, convert_to_zarr=False, verbose=True):
    """
    Download GEOS-FP data for a single day (used by parallel downloader)
    
    Args:
        date_obj: datetime object for date to download
        lat_bounds: Tuple (lat_min, lat_max)
        lon_bounds: Tuple (lon_min, lon_max)
        output_dir: Output directory
        username: NASA Earthdata username
        password: NASA Earthdata password
        progress: ProgressCounter object
        convert_to_zarr: If True, convert to Zarr format
        verbose: Whether to print messages
        
    Returns:
        tuple: (success_count, total_count) for this day
    """
    session = requests.Session()
    session.auth = (username, password)
    session.headers.update({
        'User-Agent': 'tulip-lpdm-downloader/1.0',
        'Accept': 'application/x-netcdf,application/octet-stream,*/*'
    })
    
    variables_to_download = {
        '3d': ['U', 'V', 'OMEGA', 'T', 'PS', 'H', 'PHIS', 'PL'],
        '2d_flx': ['PBLH', 'USTAR', 'HFLUX', 'Z0M', 'TLML']
    }
    
    yyyymmdd = date_obj.strftime("%Y%m%d")
    if verbose:
        print(f"\n📅 [{yyyymmdd}] Starting download...")
    
    day_success = 0
    day_total = 0
    
    hours_3d = ['00', '03', '06', '09', '12', '15', '18', '21']
    hours_2d = [f"{h:02d}" for h in range(24)]
    
    # Download 3D files
    for hour in hours_3d:
        day_total += 1
        ok = resolve_and_download(session, '3d', date_obj, hour, output_dir,
                                 variables_to_download['3d'], lat_bounds, lon_bounds, convert_to_zarr, verbose=False)
        if ok:
            day_success += 1
        progress.increment(ok)
    
    # Download 2D files
    for hour in hours_2d:
        day_total += 1
        ok = resolve_and_download(session, '2d_flx', date_obj, hour, output_dir,
                                 variables_to_download['2d_flx'], lat_bounds, lon_bounds, convert_to_zarr, verbose=False)
        if ok:
            day_success += 1
        progress.increment(ok)
    
    if verbose:
        print(f"✅ [{yyyymmdd}] Completed: {day_success}/{day_total} files")
    return day_success, day_total


def download_geosfp_parallel(start_date, end_date, lat_bounds, lon_bounds, 
                             output_dir, max_workers=5, verbose=True, convert_to_zarr=False):
    """
    Download GEOS-FP data in parallel (multiple days simultaneously)
    
    Args:
        start_date: datetime object for start date
        end_date: datetime object for end date
        lat_bounds: Tuple (lat_min, lat_max)
        lon_bounds: Tuple (lon_min, lon_max)
        output_dir: Directory to save downloaded files
        max_workers: Number of days to download simultaneously (default: 5)
                    Recommended range: 3-10 (too many may cause rate limiting)
        verbose: Whether to print progress messages
        convert_to_zarr: If True, convert to Zarr format (recommended for global data)
        
    Returns:
        bool: True if all downloads succeeded, False otherwise
    """
    
    username, password = get_netrc_auth()
    if not username:
        return False
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate list of dates
    dates = []
    current_date = start_date
    while current_date <= end_date:
        dates.append(current_date)
        current_date += timedelta(days=1)
    
    if verbose:
        print(f"\n🚀 Parallel GEOS-FP download: {len(dates)} days with {max_workers} workers")
        print(f"📁 Output directory: {output_dir}")
        print(f"🌍 Domain: lat={lat_bounds}, lon={lon_bounds}\n")
    
    progress = ProgressCounter()
    
    # Download days in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_date = {
            executor.submit(download_geosfp_single_day, date, lat_bounds, lon_bounds, 
                          output_dir, username, password, progress, convert_to_zarr, verbose): date
            for date in dates
        }
        
        completed = 0
        for future in as_completed(future_to_date):
            date = future_to_date[future]
            completed += 1
            try:
                day_success, day_total = future.result()
                if verbose:
                    print(f"\n📊 Progress: {completed}/{len(dates)} days completed")
            except Exception as e:
                if verbose:
                    print(f"\n❌ [{date.strftime('%Y%m%d')}] Error: {e}")
    
    # Final summary
    success_count, total_count = progress.get_counts()
    if verbose:
        print(f"\n{'='*60}")
        print(f"📊 GEOS-FP Parallel Summary:")
        print(f"   • Days processed: {len(dates)}")
        print(f"   • Files downloaded: {success_count}/{total_count}")
        print(f"   • Success rate: {success_count/total_count*100:.1f}%")
        if success_count == total_count:
            print("✅ All downloads completed successfully!")
        else:
            print("⚠️ Some downloads failed")
        print(f"{'='*60}\n")
    
    return success_count == total_count
