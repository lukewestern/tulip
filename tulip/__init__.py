"""
TULIP: Transport Using Lagrangian Inert Particles

A Lagrangian Particle Dispersion Model for atmospheric footprint calculations.
"""

__version__ = "0.1.0"
__author__ = "Luke Western"

from .footprint import run_lpdm_footprint, FootprintGrid, create_footprint_dataset
from .meteorology import UltraFastMetDataCache
from .turbulence import calculate_turbulence_at_particles_fast
from .utils import (
    degrees_to_meters, 
    meters_to_degrees,
    get_bilinear_indices_and_weights,
    bilinear_interpolate_2d,
    bilinear_interpolate_3d
)
from .download import (
    download_merra2,
    download_geosfp,
    download_geosfp_parallel,
    get_netrc_auth,
)

__all__ = [
    'run_lpdm_footprint',
    'FootprintGrid', 
    'create_footprint_dataset',
    'UltraFastMetDataCache',
    'calculate_turbulence_at_particles_fast',
    'degrees_to_meters',
    'meters_to_degrees',
    'get_bilinear_indices_and_weights',
    'bilinear_interpolate_2d',
    'bilinear_interpolate_3d',
    'download_merra2',
    'download_geosfp',
    'download_geosfp_parallel',
    'get_netrc_auth',
]
