# TULIP: Transport Using Lagrangian Inert Particles

A Lagrangian Particle Dispersion Model (LPDM) for calculating atmospheric footprints and transport using backward trajectory integration.

## Features

- **Advanced Turbulence Parameterization**: Hanna (1982) scheme with stability-dependent formulations
- **High-Performance Meteorological Data Caching**: Ultra-fast temporal interpolation with cross-day support
- **Boundary Layer Physics**: Proper PBL-top interaction with entrainment modeling
- **Flexible Grid Resolution**: Configurable horizontal and vertical grid spacing
- **Multiple Met Data Sources**: Support for MERRA-2 and GEOS-FP meteorological data
- **Height-Weighted Footprints**: STILT-like approach emphasizing surface influence

## Installation

### From source

```bash
# Clone the repository
git clone https://github.com/lukewestern/tulip.git
cd tulip

# Install in development mode
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

### Requirements

- Python ≥ 3.8
- numpy ≥ 1.20.0
- pandas ≥ 1.3.0
- xarray ≥ 0.19.0
- matplotlib ≥ 3.3.0

## Quick Start

```python
import numpy as np
from tulip import run_lpdm_footprint, create_footprint_dataset

# Set random seed for reproducibility
np.random.seed(42)

# Calculate footprint
footprint = run_lpdm_footprint(
    receptor_lon=126.3,
    receptor_lat=33.5,
    receptor_height=17.0,
    resolution_x=0.05,          # ~5.5 km
    resolution_y=0.05,          # ~5.5 km
    n_particles=10000,
    start_time="2020-01-15T12:00",
    duration_hours=72,          # 3 days backward
    footprint_bounds=((10, 70), (80, 180)),
    turbulence_scheme='hanna',
    met='geosfp',
    met_dir='/path/to/met/data/'
)

# Convert to xarray Dataset and save
ds = create_footprint_dataset(footprint, "2020-01-15T12:00")
ds.to_netcdf("footprint_output.nc")
```

## Package Structure

```
tulip/
├── __init__.py           # Package initialization and exports
├── footprint.py          # Main footprint calculation and grid management
├── turbulence.py         # Turbulence parameterization schemes
├── meteorology.py        # Met data caching and interpolation
├── transport.py          # Particle transport and boundary conditions
├── download.py           # Met data download utilities (MERRA-2, GEOS-FP)
└── utils.py              # Coordinate transformations and utilities
```

## Downloading Meteorological Data

TULIP includes utilities to download MERRA-2 and GEOS-FP data from NASA Earthdata:

### Setup NASA Earthdata Credentials

Add your credentials to `~/.netrc`:
```bash
echo "machine urs.earthdata.nasa.gov login YOUR_USERNAME password YOUR_PASSWORD" >> ~/.netrc
chmod 600 ~/.netrc
```

### Command-Line Interface

```bash
# Download MERRA-2 (2 files per day: 3D + 2D flux)
python download_met_data.py merra2 2020-01-01 2020-01-03 --output /path/to/merra2/

# Download GEOS-FP (32 files per day: 8 × 3-hourly 3D + 24 × hourly 2D)
python download_met_data.py geosfp 2020-01-01 2020-01-03 --output /path/to/geosfp/

# Parallel download (5 days at once - recommended for GEOS-FP)
python download_met_data.py geosfp 2020-01-01 2020-01-31 --output /path/to/geosfp/ --parallel 5

# Custom domain bounds
python download_met_data.py merra2 2020-01-01 2020-01-03 --lat 10 70 --lon 80 180 --output /path/
```

### Python API

```python
from datetime import datetime
from tulip import download_merra2, download_geosfp, download_geosfp_parallel

# Download MERRA-2
download_merra2(
    start_date=datetime(2020, 1, 1),
    end_date=datetime(2020, 1, 3),
    lat_bounds=(10, 70),
    lon_bounds=(80, 180),
    output_dir='/path/to/merra2/'
)

# Download GEOS-FP (sequential)
download_geosfp(
    start_date=datetime(2020, 1, 1),
    end_date=datetime(2020, 1, 3),
    lat_bounds=(10, 70),
    lon_bounds=(80, 180),
    output_dir='/path/to/geosfp/'
)

# Download GEOS-FP (parallel - faster for many days)
download_geosfp_parallel(
    start_date=datetime(2020, 1, 1),
    end_date=datetime(2020, 1, 31),
    lat_bounds=(10, 70),
    lon_bounds=(80, 180),
    output_dir='/path/to/geosfp/',
    max_workers=5  # 5 days downloading simultaneously
)
```

**Features:**
- Downloads only variables used by TULIP (U, V, OMEGA, T, PS, H, PHIS, PL, PBLH, USTAR, HFLUX, Z0M, TLML)
- Automatic domain subsetting to reduce file sizes
- Retry logic for failed downloads
- Parallel downloads for GEOS-FP (3-10 workers recommended)

## Package Structure

```
tulip/
├── __init__.py           # Package initialization and exports
├── footprint.py          # Main footprint calculation and grid management
├── turbulence.py         # Turbulence parameterization schemes
├── meteorology.py        # Met data caching and interpolation
├── transport.py          # Particle transport and boundary conditions
└── utils.py              # Coordinate transformations and utilities
```

## Example Usage

See `examples/run_footprint_example.py` for a complete example:

```bash
# Run with default settings (time index 1)
python examples/run_footprint_example.py

# Run with specific time index
python examples/run_footprint_example.py 5
```

## Documentation

### Main Functions

#### `run_lpdm_footprint()`

Calculate atmospheric footprint using backward LPDM.

**Parameters:**
- `receptor_lon`, `receptor_lat`, `receptor_height`: Receptor location
- `footprint_bounds`: Domain boundaries `((lat_min, lat_max), (lon_min, lon_max))`
- `resolution_x`, `resolution_y`: Grid resolution in degrees
- `start_time`: Start time for backward integration (receptor time)
- `duration_hours`: Duration of backward integration
- `n_particles`: Number of particles to release
- `turbulence_scheme`: `'hanna'` or `'default'`
- `met`: Meteorological data source (`'merra2'` or `'geosfp'`)
- `dt`: Timestep in seconds

**Returns:**
- `FootprintGrid` object with accumulated residence times

### Turbulence Schemes

#### Hanna (1982)
Physically-based parameterization with:
- Stability-dependent formulations (stable, neutral, unstable)
- Boundary layer and free troposphere treatments
- Convective velocity scaling
- Coriolis effects

#### Default
Simple constant turbulence parameters for testing.

## Scientific Background

TULIP implements a backward Lagrangian particle dispersion model following principles from:

- **Hanna (1982)**: Turbulence parameterization in the boundary layer
- **Lin et al. (2003)**: STILT model footprint calculation approach
- **Brown (1973)**: Free troposphere turbulence
- **FLEXPART**: PBL-top entrainment modeling

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Citation

If you use TULIP in your research, please cite:

```
Western, L. (2025). TULIP: Transport Using Lagrangian Inert Particles.
GitHub repository: https://github.com/lukewestern/tulip
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

Luke Western - [GitHub](https://github.com/lukewestern)
