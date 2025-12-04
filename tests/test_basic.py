"""Basic tests for TULIP package."""

import numpy as np
import pytest
from tulip import (
    FootprintGrid,
    create_footprint_dataset,
    degrees_to_meters,
    meters_to_degrees,
)


def test_package_import():
    """Test that package imports correctly."""
    import tulip
    assert tulip.__version__ == "0.1.0"


def test_coordinate_conversion():
    """Test coordinate conversion functions."""
    # Test conversion
    lon, lat = 126.3, 33.5
    ref_lat = 33.5
    
    x, y = degrees_to_meters(lon, lat, ref_lat=ref_lat)
    lon_back, lat_back = meters_to_degrees(x, y, ref_lat=ref_lat)
    
    # Should be close (within floating point precision)
    assert np.abs(lon - lon_back) < 1e-6
    assert np.abs(lat - lat_back) < 1e-6


def test_footprint_grid_creation():
    """Test FootprintGrid initialization."""
    lat_bounds = (30, 40)
    lon_bounds = (120, 130)
    resolution = 0.1
    
    grid = FootprintGrid(lat_bounds, lon_bounds, resolution, resolution)
    
    # Check dimensions are correct (close to expected, may vary by 1 due to arange)
    # Expected: (max-min)/resolution = 100, actual may be 100 or 101 due to endpoint handling
    assert 100 <= len(grid.lat_centers) <= 101
    assert 100 <= len(grid.lon_centers) <= 101
    assert grid.footprint.shape == (len(grid.lat_centers), len(grid.lon_centers))


def test_footprint_grid_add_particles():
    """Test adding particles to footprint grid."""
    grid = FootprintGrid((30, 40), (120, 130), 1.0, 1.0)
    
    # Add some particles
    lats = np.array([31.5, 32.5, 33.5])
    lons = np.array([121.5, 122.5, 123.5])
    weights = np.array([1.0, 2.0, 3.0])
    
    grid.add_particles(lats, lons, weights)
    
    # Check that footprint has non-zero values
    assert np.sum(grid.footprint) > 0


def test_create_footprint_dataset():
    """Test footprint dataset creation."""
    grid = FootprintGrid((30, 40), (120, 130), 1.0, 1.0)
    grid.footprint[0, 0] = 1.0  # Add some data
    
    ds = create_footprint_dataset(grid, "2020-01-01T00:00")
    
    # Check dataset structure
    assert 'footprint' in ds.data_vars
    assert 'latitude' in ds.coords
    assert 'longitude' in ds.coords
    assert 'time' in ds.coords
    assert ds.footprint.shape == (1, 10, 10)


def test_coordinate_array_handling():
    """Test coordinate functions with arrays."""
    lons = np.array([120.0, 125.0, 130.0])
    lats = np.array([30.0, 35.0, 40.0])
    ref_lat = 35.0
    
    x, y = degrees_to_meters(lons, lats, ref_lat=ref_lat)
    
    assert x.shape == lons.shape
    assert y.shape == lats.shape


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
