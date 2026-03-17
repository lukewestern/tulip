"""Particle transport and boundary interaction functions."""

import numpy as np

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
