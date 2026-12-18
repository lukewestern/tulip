# TULIP: Transport Using Lagrangian Inert Particles

A Lagrangian Particle Dispersion Model (LPDM) for calculating atmospheric footprints and transport using backward trajectory integration.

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
    resolution_x=0.1,          # ~11 km
    resolution_y=0.1,          # ~11 km
    n_particles=5000,
    start_time="2020-01-15T12:00",
    duration_hours=72,          # 3 days backward
    footprint_bounds=((10, 70), (80, 180)), # Latitude min/max, longitude min/max
    met='geosfp',
    met_dir='/path/to/met/data/',  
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

First, register for an account to access NASA products.
Add your credentials to `~/.netrc`:
```bash
echo "machine urs.earthdata.nasa.gov login YOUR_USERNAME password YOUR_PASSWORD" >> ~/.netrc
chmod 600 ~/.netrc
```

### Command-Line Interface

The download scripts will only save the variables needed by TULIP.
You can also save only a subset in space if working on a limited domain.
There are options to save either as NetCDF format (default) or Zarr.
```bash
# Download MERRA-2 (2 files per day: 3D + 2D flux)
python download_met_data.py merra2 2020-01-01 2020-01-03 --output /path/to/merra2/

# Download GEOS-FP (32 files per day: 8 × 3-hourly 3D + 24 × hourly 2D)
python download_met_data.py geosfp 2020-01-01 2020-01-03 --output /path/to/geosfp/

# Parallel download (5 days at once - recommended for GEOS-FP)
python download_met_data.py geosfp 2020-01-01 2020-01-31 --output /path/to/geosfp/ --parallel 5

# Custom domain bounds
python download_met_data.py merra2 2020-01-01 2020-01-03 --lat 10 70 --lon 80 180 --output /path/

# Download global data as Zarr (recommended for multiple regions)
python download_met_data.py merra2 2020-01-01 2020-01-31 --output /path/to/merra2/ --zarr
```

**Format Options:**
TULIP can run with either NetCDF or Zarr formatted meteorological data.
NetCDF is more commonly used and simpler if you are planning to run over the same domain.
Zarr is much faster if you save global meteorological data and will be running over multiple subregions.
- **NetCDF4 (default)**: Compressed NetCDF, good for single-region studies
- **Zarr (`--zarr`)**: Chunked format optimized for regional access from global data
  - Use when analyzing multiple different regions from same time period
  - Much faster regional reads compared to global NetCDF
  - Automatically chunks: lat=60°, lon=100° (optimized for ~60°×100° domains)

Note that the ultimate save directory must be named either merra2 or geosfp.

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
- Optional Zarr conversion for faster regional access from global data

### Converting Existing Files to Zarr

If you have existing NetCDF files and want to convert them to Zarr:

```bash
# Convert individual MERRA-2 files
python convert_to_zarr.py /path/to/merra2/*.nc4 --output /path/to/merra2_zarr/

# Convert GEOS-FP files (consolidate daily timesteps)
python convert_to_zarr.py /path/to/geosfp/*.nc4 --output /path/to/geosfp_zarr/ --consolidate-daily

# Custom chunking
python convert_to_zarr.py /path/to/merra2/*.nc4 --output /path/to/zarr/ --lat-chunk 90 --lon-chunk 144
```

The conversion script:
- Automatically detects MERRA-2 vs GEOS-FP format
- Consolidates GEOS-FP hourly files into daily Zarr stores (optional)
- Uses optimal chunking for regional access (customizable)
- Preserves compression (typically same disk usage as compressed NetCDF)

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
- `turbulence_scheme`: `'hanna'` or `'default'` (`'hanna'` is confusingly the default option, strongly recommended)
- `met`: Meteorological data source (`'merra2'` or `'geosfp'`)
- `spatial_interp`: `'nearest'` (default) or `'bilinear'` - spatial interpolation method
- `dt`: Maximum meteorology refresh interval in seconds (default 300)
- `max_substep`: Maximum internal transport step in seconds (default 120); each particle uses shorter adaptive steps where required

For faster transport, install `pip install -e '.[speed]'` to enable the optional
Numba kernels automatically. The first run includes compilation overhead.
Set `TULIP_DISABLE_JIT=1` before starting Python to use the NumPy reference
kernels. See [physics and performance notes](docs/physics.md#performance).

**Returns:**
- `FootprintGrid` object with integrated footprint.

## Transport physics

Surface density and particle levels are located from geometric height. The
`lev` coordinate in MERRA-2 and GEOS-FP `Nv` files is a model-layer label;
pressure comes from `PL`. Boundary-layer turbulence uses the Gaussian Hanna
equations, with stability determined by `h/abs(L)`, local initial velocities,
and along-/cross-wind horizontal components. Shallow PBL heights are retained.

Transport uses spherical east/north displacements and a joint Ornstein–Uhlenbeck
velocity/displacement update. Each particle takes independent adaptive steps
within a meteorology interval. Residence is integrated along the numerical
path, including layer, ground, PBL-interface, grid-cell and domain crossings.
Mean vertical advection includes changes in pressure-surface height and terrain;
it obeys an impermeable ground condition and has no arbitrary velocity clipping.

These corrections change previously calculated footprints. For quantitative
applications, check particle-count and timestep convergence, including smaller
`dt` and `max_substep`. Use `spatial_interp='bilinear'` for continuous sampling
of the resolved mean meteorology. See [physics and validation notes](docs/physics.md)
for the equations, numerical approximations and remaining model limitations.

Vertical interpolation reuses shared lookups, and FT turbulence columns are
cached within each meteorology interval. The daily meteorology cache retains
at most three days to bound memory use on long runs. A short, reproducible
[transport benchmark](benchmarks/benchmark_transport.py) and profiling
instructions are described in the [performance notes](docs/physics.md#performance).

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

Luke Western - [GitHub](https://github.com/lukewestern), [email](lwestern@mit.edu)
