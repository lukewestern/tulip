#!/usr/bin/env python
"""
Command-line interface for downloading MERRA-2 and GEOS-FP meteorological data.

This script provides a convenient way to download met data required by TULIP
from NASA Earthdata servers.

Usage:
    python download_met_data.py merra2 2020-01-01 2020-01-03 --output /path/to/merra2/
    python download_met_data.py geosfp 2020-01-01 2020-01-31 --output /path/to/geosfp/ --parallel 5
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from tulip import download_merra2, download_geosfp, download_geosfp_parallel


def parse_date(date_str):
    """Parse date string in YYYY-MM-DD format."""
    try:
        return datetime.strptime(date_str, '%Y-%m-%d')
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid date format: '{date_str}'. Expected YYYY-MM-DD"
        )


def main():
    parser = argparse.ArgumentParser(
        description='Download MERRA-2 or GEOS-FP meteorological data for TULIP',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download MERRA-2 for 3 days
  %(prog)s merra2 2020-01-01 2020-01-03 --output /path/to/merra2/

  # Download GEOS-FP with parallel downloads
  %(prog)s geosfp 2020-01-01 2020-01-31 --output /path/to/geosfp/ --parallel 5

  # Custom domain bounds
  %(prog)s merra2 2020-01-01 2020-01-03 --lat 10 70 --lon 80 180 --output /path/

Note: The output directory name should end with either 'merra2' or 'geosfp'.
      Credentials must be configured in ~/.netrc for urs.earthdata.nasa.gov
        """
    )
    
    parser.add_argument(
        'dataset',
        choices=['merra2', 'geosfp'],
        help='Dataset to download (MERRA-2 or GEOS-FP)'
    )
    
    parser.add_argument(
        'start_date',
        type=parse_date,
        help='Start date (YYYY-MM-DD)'
    )
    
    parser.add_argument(
        'end_date',
        type=parse_date,
        help='End date (YYYY-MM-DD), inclusive'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        required=True,
        help='Output directory (should end with merra2/ or geosfp/)'
    )
    
    parser.add_argument(
        '--lat',
        nargs=2,
        type=float,
        metavar=('MIN', 'MAX'),
        default=(-90, 90),
        help='Latitude bounds (default: -90 90)'
    )
    
    parser.add_argument(
        '--lon',
        nargs=2,
        type=float,
        metavar=('MIN', 'MAX'),
        default=(-180, 180),
        help='Longitude bounds (default: -180 180)'
    )
    
    parser.add_argument(
        '--parallel', '-p',
        type=int,
        metavar='N',
        help='Number of parallel downloads (GEOS-FP only, recommended: 3-10)'
    )
    
    parser.add_argument(
        '--zarr',
        action='store_true',
        help='Convert to Zarr format after download (for global data with multiple regions)'
    )
    
    args = parser.parse_args()
    
    # Validate dates
    if args.end_date < args.start_date:
        print(f"Error: End date ({args.end_date.date()}) is before start date ({args.start_date.date()})",
              file=sys.stderr)
        sys.exit(1)
    
    # Validate output directory name
    output_path = Path(args.output)
    if args.dataset == 'merra2' and not str(output_path).rstrip('/').endswith('merra2'):
        print("Warning: Output directory should end with 'merra2'", file=sys.stderr)
    elif args.dataset == 'geosfp' and not str(output_path).rstrip('/').endswith('geosfp'):
        print("Warning: Output directory should end with 'geosfp'", file=sys.stderr)
    
    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Prepare bounds
    lat_bounds = tuple(args.lat)
    lon_bounds = tuple(args.lon)
    
    # Display configuration
    print("=" * 70)
    print(f"TULIP Met Data Download: {args.dataset.upper()}")
    print("=" * 70)
    print(f"Date range: {args.start_date.date()} to {args.end_date.date()}")
    print(f"Lat bounds: {lat_bounds[0]}° to {lat_bounds[1]}°")
    print(f"Lon bounds: {lon_bounds[0]}° to {lon_bounds[1]}°")
    print(f"Output dir: {output_path.absolute()}")
    
    if args.dataset == 'geosfp' and args.parallel:
        print(f"Parallel downloads: {args.parallel} workers")
    
    if args.zarr:
        print(f"Format: Zarr (optimized for regional access)")
    else:
        print(f"Format: NetCDF4 (compressed)")
    
    print()
    
    # Download data
    try:
        if args.dataset == 'merra2':
            print("Downloading MERRA-2 data (2 files per day)...")
            download_merra2(
                start_date=args.start_date,
                end_date=args.end_date,
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                output_dir=str(output_path),
                convert_to_zarr=args.zarr
            )
        
        elif args.dataset == 'geosfp':
            if args.parallel:
                print(f"Downloading GEOS-FP data with {args.parallel} parallel workers...")
                print("(32 files per day: 8 × 3-hourly 3D + 24 × hourly 2D)")
                download_geosfp_parallel(
                    start_date=args.start_date,
                    end_date=args.end_date,
                    lat_bounds=lat_bounds,
                    lon_bounds=lon_bounds,
                    output_dir=str(output_path),
                    max_workers=args.parallel,
                    convert_to_zarr=args.zarr
                )
            else:
                print("Downloading GEOS-FP data (sequential)...")
                print("(32 files per day: 8 × 3-hourly 3D + 24 × hourly 2D)")
                print("Tip: Use --parallel N for faster downloads")
                download_geosfp(
                    start_date=args.start_date,
                    end_date=args.end_date,
                    lat_bounds=lat_bounds,
                    lon_bounds=lon_bounds,
                    output_dir=str(output_path),
                    convert_to_zarr=args.zarr
                )
        
        print()
        print("=" * 70)
        print("✓ Download completed successfully!")
        print("=" * 70)
        
    except Exception as e:
        print()
        print("=" * 70)
        print(f"✗ Download failed: {e}", file=sys.stderr)
        print("=" * 70)
        print("\nTroubleshooting:", file=sys.stderr)
        print("1. Check your NASA Earthdata credentials in ~/.netrc", file=sys.stderr)
        print("2. Verify internet connection", file=sys.stderr)
        print("3. Check available disk space", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
