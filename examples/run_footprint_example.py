#!/usr/bin/env python
"""
Example script for running TULIP footprint calculations.

This script demonstrates how to use the TULIP package to calculate
atmospheric footprints using backward Lagrangian particle dispersion modeling.
"""

import sys
import numpy as np
import pandas as pd
from tulip import run_lpdm_footprint, create_footprint_dataset


def main():
    """Run footprint calculation example."""
    
    # Set numpy seed for reproducibility
    np.random.seed(101)

    # Get time index from command line argument if provided
    time_ind_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    time_ind = int(time_ind_arg - 1)

    # ===== CONFIGURATION =====
    # Receptor location and height
    release_lon = 126.3  # longitude
    release_lat = 33.5   # latitude  
    release_height = 17.0  # height above ground in meters
    
    # Meteorological data source
    met_data = "geosfp"  # Options: "merra2" or "geosfp"
    met_dir = "/home/lwestern/agage/meteorology/"  # Directory containing met data
    
    # Domain boundaries
    lat_min, lat_max = 10, 70
    lon_min, lon_max = 80, 180

    # Generate release times (every 3 hours for January 2020)
    date_range = pd.date_range(
        start="2020-01-01 00:00", 
        end="2020-01-31 23:59", 
        freq="3h"
    )
    
    # Format each datetime in the desired "YYYY-MM-DDTHH:MM" format
    release_times = [timestamp.strftime("%Y-%m-%dT%H:%M") for timestamp in date_range]
    
    # Select the release time based on time index
    release_time = release_times[time_ind]
    
    print(f"Running footprint calculation for {release_time}")
    print(f"Using {met_data.upper()} meteorological data")
    print()

    # ===== RUN FOOTPRINT CALCULATION =====
    footprint_result = run_lpdm_footprint(
        receptor_lon=release_lon,
        receptor_lat=release_lat, 
        receptor_height=release_height,
        resolution_x=0.352,        # ~40 km longitude resolution 
        resolution_y=0.234,        # ~26 km latitude resolution
        n_particles=20000,         # Number of particles
        start_time=release_time,   # Explicit start time
        duration_hours=24*20,      # 20 days backward
        footprint_bounds=((lat_min, lat_max), (lon_min, lon_max)),
        turbulence_scheme='hanna',
        dt=60*5,                   # 5-minute meteorology refresh
        max_substep=120.,          # Transport cap; adaptive steps can be shorter
        met=met_data,
        met_dir=met_dir,
        spatial_interp='nearest'   # Options: 'nearest' (fast) or 'bilinear' (more accurate)
    )

    # ===== SAVE RESULTS =====
    # Convert to xarray dataset
    ds = create_footprint_dataset(footprint_result, release_time)
    
    # Save to NetCDF
    output_file = f"/home/lwestern/LPDM/ncdf_outputs/footprint_GSN_{met_data}_{release_time}.nc"
    ds.to_netcdf(output_file)
    
    print()
    print(f"Results saved to: {output_file}")
    print("Done!")


if __name__ == "__main__":
    main()
