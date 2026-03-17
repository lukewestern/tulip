#!/usr/bin/env python
"""
Convert meteorological NetCDF files to Zarr format for faster regional access

This utility converts existing MERRA-2 or GEOS-FP NetCDF files to Zarr format
with optimal chunking for regional LPDM footprint calculations.

Usage:
    python convert_to_zarr.py /path/to/merra2/*.nc4 --output /path/to/merra2_zarr/
    python convert_to_zarr.py /path/to/geosfp/*.nc4 --output /path/to/geosfp_zarr/ --consolidate-daily
"""

import argparse
import os
import sys
from pathlib import Path
import xarray as xr
from datetime import datetime
import glob


def convert_single_file(nc_file, output_dir, chunks, verbose=True):
    """
    Convert a single NetCDF file to Zarr
    
    Args:
        nc_file: Path to NetCDF file
        output_dir: Output directory for Zarr stores
        chunks: Dictionary of chunk sizes
        verbose: Print progress messages
        
    Returns:
        bool: True if successful
    """
    try:
        nc_path = Path(nc_file)
        zarr_name = nc_path.stem + '.zarr'
        zarr_path = Path(output_dir) / zarr_name
        
        # Skip if already converted
        if zarr_path.exists():
            if verbose:
                print(f"  ⊘ {nc_path.name} already converted, skipping")
            return True
        
        if verbose:
            print(f"  📦 Converting {nc_path.name}...")
        
        # Open NetCDF and rechunk
        ds = xr.open_dataset(nc_file)
        
        # Filter chunks to only include dimensions that exist in this dataset
        valid_chunks = {k: v for k, v in chunks.items() if k in ds.dims}
        ds_rechunked = ds.chunk(valid_chunks)
        
        # Create compression encoding for all variables
        # Use Zarr v3 codecs API
        from zarr.codecs import BloscCodec
        compressor = BloscCodec(cname='zstd', clevel=4, shuffle='shuffle')
        
        encoding = {}
        for var in ds.data_vars:
            encoding[var] = {'compressors': [compressor]}
        
        # Write to Zarr with compression
        ds_rechunked.to_zarr(zarr_path, mode='w', consolidated=True, encoding=encoding)
        
        # Calculate sizes
        nc_size = nc_path.stat().st_size / 1024 / 1024  # MB
        zarr_size = sum(
            f.stat().st_size for f in zarr_path.rglob('*') if f.is_file()
        ) / 1024 / 1024
        
        ds.close()
        
        if verbose:
            print(f"  ✓ {nc_path.name}: {nc_size:.1f}MB → {zarr_size:.1f}MB ({zarr_size/nc_size*100:.1f}%)")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Failed to convert {nc_file}: {e}", file=sys.stderr)
        return False


def consolidate_geosfp_daily(nc_files, output_dir, chunks, verbose=True):
    """
    Consolidate GEOS-FP files for a single day into one Zarr store
    
    Args:
        nc_files: List of NetCDF files for one day (sorted)
        output_dir: Output directory
        chunks: Chunk sizes
        verbose: Print messages
        
    Returns:
        bool: True if successful
    """
    try:
        # Extract date from first file
        # Example: GEOS.fp.asm.inst3_3d_asm_Nv.20200115_0000.V01.nc4
        first_file = Path(nc_files[0]).name
        date_str = first_file.split('.')[-3].split('_')[0]  # Extract YYYYMMDD
        
        # Determine if 3D or 2D based on filename
        if 'inst3_3d' in first_file:
            zarr_name = f"GEOS.fp.asm.inst3_3d_asm_Nv.{date_str}.zarr"
        else:
            zarr_name = f"GEOS.fp.asm.tavg1_2d_flx_Nx.{date_str}.zarr"
        
        zarr_path = Path(output_dir) / zarr_name
        
        # Skip if already converted
        if zarr_path.exists():
            if verbose:
                print(f"  ⊘ {date_str} ({ftype}) already converted, skipping")
            return True
        
        if verbose:
            print(f"  📦 Consolidating {len(nc_files)} files for {date_str}...")
        
        # Open all files and concatenate
        datasets = [xr.open_dataset(f) for f in nc_files]
        ds_concat = xr.concat(datasets, dim='time')
        
        # Create compression encoding for all variables
        # Use Zarr v3 codecs API
        from zarr.codecs import BloscCodec
        compressor = BloscCodec(cname='zstd', clevel=4, shuffle='shuffle')
        
        encoding = {}
        for var in ds_concat.data_vars:
            encoding[var] = {'compressors': [compressor]}
        
        # Rechunk and save with compression
        # Filter chunks to only include dimensions that exist in this dataset
        valid_chunks = {k: v for k, v in chunks.items() if k in ds_concat.dims}
        ds_rechunked = ds_concat.chunk(valid_chunks)
        ds_rechunked.to_zarr(zarr_path, mode='w', consolidated=True, encoding=encoding)
        
        # Calculate sizes
        total_nc_size = sum(Path(f).stat().st_size for f in nc_files) / 1024 / 1024
        zarr_size = sum(
            f.stat().st_size for f in zarr_path.rglob('*') if f.is_file()
        ) / 1024 / 1024
        
        # Close all
        for ds in datasets:
            ds.close()
        
        if verbose:
            print(f"  ✓ {date_str}: {total_nc_size:.1f}MB → {zarr_size:.1f}MB ({zarr_size/total_nc_size*100:.1f}%)")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Failed to consolidate {date_str}: {e}", file=sys.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Convert meteorological NetCDF files to Zarr format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert MERRA-2 files
  %(prog)s /data/merra2/*.nc4 --output /data/merra2_zarr/

  # Convert GEOS-FP files (consolidate daily)
  %(prog)s /data/geosfp/*.nc4 --output /data/geosfp_zarr/ --consolidate-daily

  # Custom chunking
  %(prog)s /data/merra2/*.nc4 --output /data/merra2_zarr/ --lat-chunk 90 --lon-chunk 144

Chunk Sizes:
  Default chunks are optimized for regional domains (~60° × 100°)
  - lat: 60 (good for 10-70°N domains)
  - lon: 100 (good for 80-180°E domains)
  - time: -1 (keep all together)
  - lev: -1 (keep all together)
        """
    )
    
    parser.add_argument(
        'files',
        nargs='+',
        help='NetCDF files to convert (can use wildcards)'
    )
    
    parser.add_argument(
        '--output', '-o',
        required=True,
        help='Output directory for Zarr stores'
    )
    
    parser.add_argument(
        '--consolidate-daily',
        action='store_true',
        help='Consolidate GEOS-FP files by day (recommended for GEOS-FP)'
    )
    
    parser.add_argument(
        '--lat-chunk',
        type=int,
        default=60,
        help='Latitude chunk size (default: 60)'
    )
    
    parser.add_argument(
        '--lon-chunk',
        type=int,
        default=100,
        help='Longitude chunk size (default: 100)'
    )
    
    parser.add_argument(
        '--time-chunk',
        type=int,
        default=-1,
        help='Time chunk size, -1 for all (default: -1)'
    )
    
    parser.add_argument(
        '--lev-chunk',
        type=int,
        default=-1,
        help='Vertical level chunk size, -1 for all (default: -1)'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Expand file patterns
    all_files = []
    for pattern in args.files:
        all_files.extend(glob.glob(pattern))
    
    all_files = sorted(set(all_files))  # Remove duplicates and sort
    
    if not all_files:
        print("Error: No files found matching patterns", file=sys.stderr)
        sys.exit(1)
    
    # Define chunks
    chunks = {
        'time': args.time_chunk,
        'lev': args.lev_chunk,
        'lat': args.lat_chunk,
        'lon': args.lon_chunk,
    }
    # Remove chunks for dimensions that might not exist
    chunks = {k: v for k, v in chunks.items() if v != 0}
    
    print("=" * 70)
    print("NetCDF → Zarr Conversion")
    print("=" * 70)
    print(f"Files to convert: {len(all_files)}")
    print(f"Output directory: {output_dir.absolute()}")
    print(f"Chunking strategy: {chunks}")
    if args.consolidate_daily:
        print("Mode: Consolidate GEOS-FP files by day")
    print()
    
    success_count = 0
    
    if args.consolidate_daily:
        # Group files by date and type
        files_by_day = {}
        for f in all_files:
            fname = Path(f).name
            # Extract date (YYYYMMDD)
            parts = fname.split('.')
            for part in parts:
                if '_' in part and len(part.split('_')[0]) == 8:
                    date_str = part.split('_')[0]
                    break
            else:
                continue
            
            # Determine type (3D or 2D)
            if 'inst3_3d' in fname:
                key = (date_str, '3d')
            elif 'tavg1_2d' in fname:
                key = (date_str, '2d')
            else:
                continue
            
            if key not in files_by_day:
                files_by_day[key] = []
            files_by_day[key].append(f)
        
        # Convert each group
        for (date_str, ftype), files in sorted(files_by_day.items()):
            if consolidate_geosfp_daily(sorted(files), output_dir, chunks, verbose=True):
                success_count += 1
        
        total_count = len(files_by_day)
        
    else:
        # Convert files individually
        for nc_file in all_files:
            if convert_single_file(nc_file, output_dir, chunks, verbose=True):
                success_count += 1
        
        total_count = len(all_files)
    
    # Summary
    print()
    print("=" * 70)
    print(f"Conversion Summary: {success_count}/{total_count} successful")
    if success_count == total_count:
        print("✅ All conversions completed successfully!")
    else:
        print(f"⚠️ {total_count - success_count} conversions failed")
    print("=" * 70)


if __name__ == '__main__':
    main()
