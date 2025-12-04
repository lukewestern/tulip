"""Particle transport and boundary interaction functions."""

import numpy as np


def pbl_boundary_interaction(z, w_turb, pblh, dt,
                             entrain_rate=0.02,     # typical entrainment rate [s⁻¹]
                             damping=1.0):
    """
    Correct Thomson/NAME-style PBL-top interaction.
    
    Inputs:
      z          : particle height AGL (m)
      w_turb     : turbulent vertical velocity (m/s)
      pblh       : PBL height (m)
      dt         : timestep (s)
      entrain_rate : entrainment probability per second
      damping    : reflection damping factor (1=no damping)

    Returns:
      w_new : updated turbulent vertical velocity
      crossed : boolean: True if particle allowed to enter free troposphere
    """

    z = np.asarray(z, dtype=float)
    w = np.asarray(w_turb, dtype=float)
    h = np.asarray(pblh, dtype=float)

    # Predict new height
    z_new = z + w * np.random.normal(size=w.shape) * dt

    # Identify upward crossings only
    upward_crossing = (z <= h) & (z_new > h)

    # Default outputs
    w_new = w.copy()
    crossed = np.zeros_like(w, dtype=bool)

    if not np.any(upward_crossing):
        return w_new, crossed

    # Probability of entrainment into FT (NAME/FLEXPART-like)
    # Simple exponential survival model
    p_enter = 1.0 - np.exp(-entrain_rate * dt)

    # Draw random numbers
    rnd = np.random.rand(*w.shape)

    # Allow particles to cross
    allow = upward_crossing & (rnd < p_enter)
    crossed[allow] = True      # Mark as penetrated
    # w remains unchanged for allowed crossings

    # Reflect remaining crossing particles
    reflect = upward_crossing & (~allow)
    w_new[reflect] = -damping * w[reflect]

    return w_new, crossed


def pbl_boundary_interaction_sigma_w(z, w_turb, pblh, sigma_w,
                                     dt, transition=100.0,
                                     C=0.7, tau_ref=300.0, damping=1.0):
    """
    Vectorized PBL-top interaction using local sigma_w (std of vertical turbulence).
    
    Inputs:
      z, w_turb, pblh, sigma_w : arrays (or scalars broadcastable to same shape)
      dt : timestep in seconds
      transition : transition thickness (m)
      C : empirical constant in reflection formula
      tau_ref : timescale for mapping penetration to per-step probability (s)
      damping : if <1, damp reflected vertical velocity (w_new = -damping * w_turb)
      
    Returns:
      w_new : modified vertical velocity (m/s)
      crossed : boolean array (True if particle penetrated above PBL this step)
    """
    z = np.asarray(z, dtype=float)
    w = np.asarray(w_turb, dtype=float)
    h = np.asarray(pblh, dtype=float)
    sw = np.asarray(sigma_w, dtype=float)

    # ensure shapes align
    if sw.shape != w.shape:
        sw = np.broadcast_to(sw, w.shape)

    # masks
    # particles "in" transition region or just above it should be considered
    half = float(transition) / 2.0
    trans_bottom = h - half
    trans_top = h + half
    in_transition = (z >= trans_bottom) & (z <= trans_top)

    # initialize output
    w_new = w.copy()
    crossed = np.zeros_like(w, dtype=bool)

    if not np.any(in_transition):
        return w_new, crossed

    # safe sigma floor
    sw_safe = np.maximum(sw, 1e-3)

    # instantaneous reflection probability (FLEXPART-like)
    ratio = np.abs(w) / sw_safe
    P_reflect = np.exp(-C * ratio**2)  # large ratio => small reflect prob

    # height factor (0 below bottom -> 1 at top); optional; you can invert sign if desired
    height_frac = np.clip((z - trans_bottom) / (trans_top - trans_bottom), 0.0, 1.0)

    # effective penetration probability (blend height; tweak formula to taste)
    P_pen = (1.0 - P_reflect) * height_frac

    # per-step probability (safely map to dt)
    p_step = 1.0 - np.exp(-P_pen * dt / np.maximum(tau_ref, 1e-6))

    # random draw vectorized
    rnd = np.random.rand(*p_step.shape)
    will_penetrate = rnd < p_step

    # update: where in_transition and will_penetrate -> allow original w and mark crossed
    idx_pen = in_transition & will_penetrate
    crossed[idx_pen] = True
    w_new[idx_pen] = w[idx_pen]

    # where in_transition and NOT will_penetrate -> reflect (damped)
    # Only reflect particles moving toward the PBL top (upward motion)
    idx_reflect = in_transition & (~will_penetrate)
    moving_up = w > 0  # Create mask on full array
    
    # Reflect only upward-moving particles in transition zone
    idx_reflect_up = idx_reflect & moving_up
    w_new[idx_reflect_up] = -damping * w[idx_reflect_up]
    
    # Keep downward motion unchanged (particles moving away from boundary)
    # idx_reflect & ~moving_up particles keep their original w (already copied above)

    return w_new, crossed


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
    # Reflect at ground
    # Allow for some loss of kinetic energy on bounce
    ground_hits = z <= 1.0
    w[ground_hits] = 0.7 * np.abs(w[ground_hits])
    z[ground_hits] = np.clip(2.0 - z[ground_hits], 1.0, ztop)
    
    # If particle hits top, reverse vertical turbulent velocity AND reflect position
    # Uncomment if needed:
    # top_hits = z >= ztop
    # w[top_hits] = -np.abs(w[top_hits])
    # z[top_hits] = 2 * ztop - z[top_hits]
    
    return z, w
