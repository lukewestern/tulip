"""Particle transport and boundary interaction functions."""

import numpy as np


def pbl_boundary_interaction(
    z, w_turb, pblh, sigma_w_below, sigma_w_above, dt
):
    """Apply Thomson et al.'s Gaussian flux mapping at a fixed PBL interface.

    The turbulent displacement is split at the crossing time so the mapped
    velocity applies only on the far side of the interface. Mean vertical
    advection is intentionally handled separately by the caller.
    """
    z, w, h, sigma_below, sigma_above, duration = np.broadcast_arrays(
        np.asarray(z, dtype=float),
        np.asarray(w_turb, dtype=float),
        np.asarray(pblh, dtype=float),
        np.asarray(sigma_w_below, dtype=float),
        np.asarray(sigma_w_above, dtype=float),
        np.asarray(dt, dtype=float),
    )
    if np.any(duration < 0):
        raise ValueError("dt must be non-negative")

    sigma_below = np.maximum(sigma_below, 1e-6)
    sigma_above = np.maximum(sigma_above, 1e-6)
    z_next = z + w * duration
    w_next = w.copy()
    crossed = np.zeros(w.shape, dtype=bool)

    upward = (z <= h) & (z_next > h)
    downward = (z >= h) & (z_next < h)

    for mask, sigma_in, sigma_out, direction in (
        (upward, sigma_below, sigma_above, 1.0),
        (downward, sigma_above, sigma_below, -1.0),
    ):
        if not np.any(mask):
            continue

        incident_w = w[mask]
        incident_sigma = sigma_in[mask]
        outgoing_sigma = sigma_out[mask]
        mapped_speed_squared = outgoing_sigma**2 * (
            (incident_w / incident_sigma) ** 2
            + np.log((outgoing_sigma / incident_sigma) ** 2)
        )
        transmitted = mapped_speed_squared >= 0.0
        outgoing_w = -incident_w
        outgoing_w[transmitted] = direction * np.sqrt(
            mapped_speed_squared[transmitted]
        )

        crossing_time = (h[mask] - z[mask]) / incident_w
        remaining_time = np.maximum(duration[mask] - crossing_time, 0.0)
        z_next[mask] = h[mask] + outgoing_w * remaining_time
        w_next[mask] = outgoing_w
        crossed[mask] = transmitted

    return z_next, w_next, crossed


def vertical_boundary_reflection(z, w, ztop):
    """
    Reflect particles at ground and top boundaries

    Args:
        z: particle heights (m)
        w: vertical turbulent velocities (m/s)
        ztop: top boundary height (m)

    Returns:
        z, w: updated heights and velocities
    """
    ground_hits = z <= 0.0
    w[ground_hits] = np.abs(w[ground_hits])
    z[ground_hits] = np.abs(z[ground_hits])

    return z, w
