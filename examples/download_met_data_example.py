#!/usr/bin/env python3
"""
Example: Download meteorological data for TULIP LPDM

This example shows how to use the tulip.download module to download
MERRA-2 or GEOS-FP meteorological data programmatically.

Note, to use this you have to first set up your NASA Earthdata credentials
in a .netrc file in your home directory. 
The contents of the .netrc file should be as follows:
machine urs.earthdata.nasa.gov login <your email> password <your password>
"""

from datetime import datetime
from tulip import download_merra2, download_geosfp, download_geosfp_parallel


def example_download_merra2():
    """Download a few days of MERRA-2 data"""
    print("=" * 60)
    print("Example 1: Download MERRA-2 data")
    print("=" * 60)
    
    success = download_merra2(
        start_date=datetime(2020, 1, 1),
        end_date=datetime(2020, 1, 3),      # 3 days
        lat_bounds=(10, 70),                # Your domain
        lon_bounds=(80, 180),
        output_dir='./data/merra2/',
        verbose=True
    )
    
    if success:
        print("\n✅ MERRA-2 download completed successfully!")
    else:
        print("\n❌ MERRA-2 download had some failures")
    
    return success


def example_download_geosfp_sequential():
    """Download GEOS-FP data sequentially (one day at a time)"""
    print("\n" + "=" * 60)
    print("Example 2: Download GEOS-FP data (sequential)")
    print("=" * 60)
    
    success = download_geosfp(
        start_date=datetime(2020, 1, 1),
        end_date=datetime(2020, 1, 3),      # 3 days
        lat_bounds=(10, 70),
        lon_bounds=(80, 180),
        output_dir='./data/geosfp/',
        verbose=True
    )
    
    if success:
        print("\n✅ GEOS-FP sequential download completed successfully!")
    else:
        print("\n❌ GEOS-FP sequential download had some failures")
    
    return success


def example_download_geosfp_parallel():
    """Download GEOS-FP data in parallel (multiple days simultaneously)"""
    print("\n" + "=" * 60)
    print("Example 3: Download GEOS-FP data (parallel)")
    print("=" * 60)
    
    success = download_geosfp_parallel(
        start_date=datetime(2020, 1, 1),
        end_date=datetime(2020, 1, 10),     # 10 days
        lat_bounds=(10, 70),
        lon_bounds=(80, 180),
        output_dir='./data/geosfp_parallel/',
        max_workers=5,                      # 5 days downloading at once
        verbose=True
    )
    
    if success:
        print("\n✅ GEOS-FP parallel download completed successfully!")
    else:
        print("\n❌ GEOS-FP parallel download had some failures")
    
    return success


if __name__ == '__main__':
    # Uncomment the example you want to run
    
    # Example 1: Download MERRA-2 (2 files per day)
    # example_download_merra2()
    
    # Example 2: Download GEOS-FP sequentially (32 files per day)
    # example_download_geosfp_sequential()
    
    # Example 3: Download GEOS-FP in parallel (recommended for many days)
    # example_download_geosfp_parallel()
    
    print("\n" + "=" * 60)
    print("Note: Uncomment one of the examples above to run it.")
    print("Make sure you have NASA Earthdata credentials in ~/.netrc")
    print("=" * 60)
