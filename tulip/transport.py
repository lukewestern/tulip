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


def pbl_boundary_interaction_sigma_w_flexpart(z, w_turb, pblh, sigma_w,
                                               dt, transition=100.0,
                                               C=0.7, tau_ref=300.0, damping=1.0):
    """
    FLEXPART-style PBL-top interaction using local sigma_w (std of vertical turbulence).
    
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


def pbl_boundary_interaction_sigma_w(z, w_turb, pblh, sigma_w_below, sigma_w_above, dt):
    """
    Thomson et al. (1997) Gaussian PBL-top interaction using flux conservation.
    
    Simple approach: allow particle transmission with probability sigma_w_above/sigma_w_below,
    scaling the velocity at transmission, or apply perfect reflection. Particles from the side
    with smaller sigma_w are always transmitted.
    
    Inputs:
      z              : particle height AGL (m)
      w_turb         : turbulent vertical velocity (m/s)
      pblh           : PBL height (m)
      sigma_w_below  : std of vertical velocity in PBL (m/s)
      sigma_w_above  : std of vertical velocity above PBL in free troposphere (m/s)
      dt             : timestep (s)
      
    Returns:
      w_new  : updated turbulent vertical velocity (m/s)
      crossed : boolean array (True if particle transmitted across PBL top this step)
      
    References:
      Thomson, D. J., et al. (1997). Treatment of interactions between separating streams
      and their surroundings in Gaussian-plume models. J. Appl. Meteor., 36, 1284–1295.
      https://doi.org/10.1175/1520-0450(1997)036<1284:TOIIRW>2.0.CO;2
    """
    z = np.asarray(z, dtype=float)
    w = np.asarray(w_turb, dtype=float)
    h = np.asarray(pblh, dtype=float)
    sw_below = np.asarray(sigma_w_below, dtype=float)
    sw_above = np.asarray(sigma_w_above, dtype=float)
    
    # Ensure shapes align
    sw_below = np.broadcast_to(sw_below, w.shape)
    sw_above = np.broadcast_to(sw_above, w.shape)
    
    # Initialize outputs
    w_new = w.copy()
    crossed = np.zeros_like(w, dtype=bool)
    
    # Particles crossing from below (upward crossers)
    upward_crossing = (z <= h) & ((z + w * dt) > h)
    
    if np.any(upward_crossing):
        # Transmission probability from below: min(1, sigma_w_above / sigma_w_below)
        # Particles from side with smaller sigma_w are always transmitted
        p_transmit = np.minimum(1.0, sw_above / np.maximum(sw_below, 1e-6))
        
        # Draw random numbers for transmission decision
        rnd = np.random.rand(*w.shape)
        
        # Transmit: keep original w but scale by sigma ratio (flux conservation)
        will_transmit = upward_crossing & (rnd < p_transmit)
        w_new[will_transmit] = w[will_transmit] * (sw_above[will_transmit] / np.maximum(sw_below[will_transmit], 1e-6))
        crossed[will_transmit] = True
        
        # Reflect remaining upward-crossing particles (perfect reflection)
        will_reflect = upward_crossing & (~will_transmit)
        w_new[will_reflect] = -w[will_reflect]
    
    # Particles crossing from above (downward crossers)
    downward_crossing = (z >= h) & ((z + w * dt) < h)
    
    if np.any(downward_crossing):
        # For particles from above, transmission probability uses inverse ratio
        # min(1, sigma_w_below / sigma_w_above)
        p_transmit = np.minimum(1.0, sw_below / np.maximum(sw_above, 1e-6))
        
        # Draw random numbers for transmission decision
        rnd = np.random.rand(*w.shape)
        
        # Transmit: scale velocity by sigma ratio (flux conservation)
        will_transmit = downward_crossing & (rnd < p_transmit)
        w_new[will_transmit] = w[will_transmit] * (sw_below[will_transmit] / np.maximum(sw_above[will_transmit], 1e-6))
        crossed[will_transmit] = True
        
        # Reflect remaining downward-crossing particles (perfect reflection)
        will_reflect = downward_crossing & (~will_transmit)
        w_new[will_reflect] = -w[will_reflect]
    
    return w_new, crossed


def pbl_boundary_interaction_sigma_w_critical(z, w_turb, pblh, sigma_w_below, dt,
                                              sigma_w_ft=0.25, handle_pbl_jump="fixed_ratio"):
    """
    Thomson et al. (1997) Gaussian PBL-top interaction using critical velocity approach.
    
    Full implementation with critical velocity criterion and flux-conserving transmission.
    Particles transmit only if incident velocity magnitude exceeds critical velocity.
    Handles discontinuous PBL height jumps by either fixing w/sigma_w or resampling.
    
    Inputs:
      z              : particle height AGL (m)
      w_turb         : turbulent vertical velocity (m/s)
      pblh           : PBL height (m)
      sigma_w_below  : std of vertical velocity in PBL (m/s)
      dt             : timestep (s)
      sigma_w_ft     : std of vertical velocity in free troposphere (m/s, default 0.25)
      handle_pbl_jump : "fixed_ratio" keeps w/sigma_w constant (adiabatic);
                        "resample" redraws w from new distribution (mixes)
      
    Returns:
      w_new  : updated turbulent vertical velocity (m/s)
      crossed : boolean array (True if particle transmitted across PBL top this step)
      
    References:
      Thomson, D. J., et al. (1997). Treatment of interactions between separating streams
      and their surroundings in Gaussian-plume models. J. Appl. Meteor., 36, 1284–1295.
      The critical velocity approach ensures flux conservation via equation (2)-(5).
    """
    z = np.asarray(z, dtype=float)
    w = np.asarray(w_turb, dtype=float)
    h = np.asarray(pblh, dtype=float)
    sw_below = np.asarray(sigma_w_below, dtype=float)
    sw_above = np.asarray(sigma_w_ft, dtype=float)  # Use FT value as upper interface
    
    # Ensure shapes align
    sw_below = np.broadcast_to(sw_below, w.shape)
    sw_above = np.broadcast_to(sw_above, w.shape)
    
    # Avoid division by zero
    sw_below_safe = np.maximum(sw_below, 1e-6)
    sw_above_safe = np.maximum(sw_above, 1e-6)
    
    # Initialize outputs
    w_new = w.copy()
    crossed = np.zeros_like(w, dtype=bool)
    
    # Particles crossing from below (upward crossers)
    upward_crossing = (z <= h) & ((z + w * dt) > h)
    
    if np.any(upward_crossing):
        # Critical velocity condition: 
        # w_c = sigma_w_below * sqrt(|log(sigma_w_above^2 / sigma_w_below^2)|)
        # Particles transmit if |w| >= w_c
        
        sigma_ratio_sq = (sw_above_safe / sw_below_safe) ** 2
        
        # Only compute critical velocity when sigma_above < sigma_below
        # (otherwise all particles transmit)
        has_critical = sigma_ratio_sq < 1.0
        w_critical = np.zeros_like(w)
        w_critical[has_critical] = sw_below_safe[has_critical] * np.sqrt(
            -np.log(sigma_ratio_sq[has_critical])
        )
        
        # Particles cross incident velocity threshold
        can_transmit = upward_crossing & (np.abs(w) >= w_critical)
        
        if np.any(can_transmit):
            if handle_pbl_jump == "fixed_ratio":
                # Keep w/sigma_w fixed: scale transmitted velocity
                w_ratio = w[can_transmit] / sw_below_safe[can_transmit]
                w_new[can_transmit] = w_ratio * sw_above_safe[can_transmit]
            elif handle_pbl_jump == "resample":
                # Draw new velocity from above distribution
                w_new[can_transmit] = np.random.normal(0, sw_above_safe[can_transmit])
            
            crossed[can_transmit] = True
        
        # Reflect particles below critical velocity
        will_reflect = upward_crossing & (~can_transmit)
        w_new[will_reflect] = -w[will_reflect]
    
    # Particles crossing from above (downward crossers)
    downward_crossing = (z >= h) & ((z + w * dt) < h)
    
    if np.any(downward_crossing):
        # For particles from above, use inverse ratio
        sigma_ratio_sq = (sw_below_safe / sw_above_safe) ** 2
        
        # Critical velocity only applies when sigma_below < sigma_above
        has_critical = sigma_ratio_sq < 1.0
        w_critical = np.zeros_like(w)
        w_critical[has_critical] = sw_above_safe[has_critical] * np.sqrt(
            -np.log(sigma_ratio_sq[has_critical])
        )
        
        # Particles cross incident velocity threshold
        can_transmit = downward_crossing & (np.abs(w) >= w_critical)
        
        if np.any(can_transmit):
            if handle_pbl_jump == "fixed_ratio":
                # Keep w/sigma_w fixed
                w_ratio = w[can_transmit] / sw_above_safe[can_transmit]
                w_new[can_transmit] = w_ratio * sw_below_safe[can_transmit]
            elif handle_pbl_jump == "resample":
                # Draw new velocity from below distribution
                w_new[can_transmit] = np.random.normal(0, sw_below_safe[can_transmit])
            
            crossed[can_transmit] = True
        
        # Reflect particles below critical velocity
        will_reflect = downward_crossing & (~can_transmit)
        w_new[will_reflect] = -w[will_reflect]
    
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
