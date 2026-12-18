"""Optional single-core kernels; NumPy implementations remain the reference.

Keep the equations synchronized with turbulence.py, transport.py, utils.py
and footprint.py. No fast-math or parallel RNG is used.
"""

import os
import math
import numpy as np

try:
    if os.environ.get('TULIP_DISABLE_JIT') == '1':
        raise ImportError
    from numba import njit
except ImportError:
    vertical_counts_3d = vertical_counts_2d = accumulate_segments = integrate_ou = None
    advance_particles = hanna_profiles = nearest_levels = finish_particles = None
else:
    @njit(cache=True)
    def hanna_profiles(z, h, ust, heat, temp, rho):
        n = len(z)
        su, sv, sw = np.zeros(n), np.zeros(n), np.zeros(n)
        tu, tv, tw, grad = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        for i in range(n):
            hi, ui, qi, ti, ri = (np.float64(h[i]), np.float64(ust[i]), np.float64(heat[i]),
                                  np.float64(temp[i]), np.float64(rho[i]))
            if not np.isfinite(ri) or ri <= 0.:
                raise ValueError('Surface air density must be finite and positive')
            ui = max(ui, 1e-4)
            if not np.isfinite(qi) or not np.isfinite(ti) or ti <= 0. or not np.isfinite(ui):
                raise ValueError('Surface turbulence drivers must be finite and temperature positive')
            inv = -.4 * 9.80665 * qi / (ui**3 * ti * ri * 1005.)
            if not np.isfinite(hi) or hi <= 0. or z[i] > hi:
                continue
            zm = max(z[i], .01)
            if hi * abs(inv) < 1.:
                corr = zm / ui
                su[i] = .01 + 2. * ui * np.exp(-3e-4 * corr)
                raw = 1.3 * ui * np.exp(-2e-4 * corr)
                sw[i] = sv[i] = raw + .01
                grad[i] = -2e-4 * raw / ui
                tu[i] = tv[i] = tw[i] = .5 * zm / sw[i] / (1. + 1.5e-3 * corr)
            elif inv > 0.:
                eta = min(zm / hi, 1.)
                su[i] = .01 + 2. * ui * (1. - eta)
                sw[i] = sv[i] = .01 + 1.3 * ui * (1. - eta)
                grad[i] = -1.3 * ui / hi
                tu[i] = .15 * hi / su[i] * math.sqrt(eta)
                tv[i] = .467 * tu[i]
                tw[i] = .1 * hi / sw[i] * eta**.8
            elif inv < 0.:
                eta = min(zm / hi, 1.)
                su[i] = sv[i] = .01 + ui * np.cbrt(12. - .5 * hi * inv)
                wstar2 = np.cbrt(9.80665 * hi * qi / (ti * ri * 1005.))**2
                raw = math.sqrt(1.2 * wstar2 * (1. - .9 * eta) * eta**(2./3.)
                                + (1.8 - 1.4 * eta) * ui**2)
                sw[i] = raw + .01
                grad[i] = (-1.4 * ui**2 + wstar2 * (.8 * eta**(-1./3.) - 1.8 * eta**(2./3.))) / (2. * raw * hi)
                tu[i] = tv[i] = .15 * hi / su[i]
                abs_z_over_l = zm * abs(inv)
                if abs_z_over_l < 1.:
                    tw[i] = .1 * zm / (sw[i] * (.55 - .38 * abs_z_over_l))
                elif eta < .1:
                    tw[i] = .59 * zm / sw[i]
                else:
                    tw[i] = .15 * hi / sw[i] * (-np.expm1(-5. * eta))
            if z[i] < .01:
                grad[i] = 0.
            tu[i], tv[i], tw[i] = max(tu[i], 10.), max(tv[i], 10.), max(tw[i], 30.)
        return su, sv, sw, tu, tv, tw, grad

    @njit(cache=True, inline='always')
    def _ou_one(w, variance, tau, dt, n1, n2, drift):
        r = dt / tau
        q = -np.expm1(-r)
        velocity = (1. - q) * w + math.sqrt(variance * q * (2. - q)) * n1 + drift * tau * q
        if r < 1e-3:
            residual = r**3 / 6. * (1. - r**2 / 10. + 17. * r**4 / 1680.)
            r_minus_q = r**2 * (.5 - r / 6. + r**2 / 24. - r**3 / 120.)
        else:
            residual = 2. * r - 4. * np.tanh(r / 2.)
            r_minus_q = r - q
        correlated = math.sqrt(max(q**3 / (2. - q), 0.))
        displacement = (tau * q * w + drift * tau**2 * r_minus_q
                        + math.sqrt(variance) * tau
                        * (correlated * n1 + math.sqrt(max(residual, 0.)) * n2))
        return velocity, displacement

    @njit(cache=True)
    def advance_particles(lon, lat, z, u, v, w, su2, sv2, sw2, tu, tv, tw,
                          gradient, um, vm, wm, drift, h, remaining, cap, layer, noise):
        n = len(z)
        step, unew, vnew, wnew = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
        dz, newlon, newlat = np.empty(n), np.empty(n), np.empty(n)
        for i in range(n):
            sigma = math.sqrt(sw2[i])
            speed = abs(w[i]) + abs(wm[i]) + 3. * sigma
            dt = min(cap, remaining[i])
            g = abs(gradient[i]) * speed
            if g > 0.:
                dt = min(dt, .1 * sigma / g)
            if abs(drift[i]) > 0.:
                dt = min(dt, .2 * sigma / abs(drift[i]))
            valid_h = np.isfinite(h[i]) and h[i] > 0.
            depth = min(h[i], layer) if valid_h else layer
            if speed > 0.:
                dt = min(dt, .25 * depth / speed)
            if z[i] < speed * dt or (valid_h and abs(z[i] - h[i]) < speed * dt):
                dt = min(dt, .1 * tw[i])
            if not np.isfinite(dt) or dt <= 0. or (dt < 1e-7 and remaining[i] > 1e-6):
                raise RuntimeError('Turbulence requires an unresolved transport substep; check meteorology')
            step[i] = dt
            wind = np.hypot(um[i], vm[i])
            c = um[i] / wind if wind > 1e-8 else 1.
            s = vm[i] / wind if wind > 1e-8 else 0.
            along, da = _ou_one(c * u[i] + s * v[i], su2[i], tu[i], dt, noise[0, i], noise[1, i], 0.)
            cross, dc = _ou_one(-s * u[i] + c * v[i], sv2[i], tv[i], dt, noise[2, i], noise[3, i], 0.)
            wnew[i], dz[i] = _ou_one(w[i], sw2[i], tw[i], dt, noise[4, i], noise[5, i], drift[i])
            unew[i], vnew[i] = c * along - s * cross, s * along + c * cross
            north = -vm[i] * dt + s * da + c * dc
            east = -um[i] * dt + c * da - s * dc
            newlat[i] = lat[i] + np.rad2deg(north / 6371000.)
            cosine = np.cos(np.deg2rad(.5 * (lat[i] + newlat[i])))
            if abs(cosine) < 1e-8 or abs(newlat[i]) >= 90.:
                raise ValueError('Particle crossed a geographic pole; use a domain away from the poles')
            newlon[i] = lon[i] + np.rad2deg(east / (6371000. * cosine))
        return step, unew, vnew, wnew, dz, newlon, newlat

    @njit(cache=True)
    def integrate_ou(w, sigma2, tau, dt, noise, displacement_noise, drift):
        velocity, displacement = np.empty(len(w)), np.empty(len(w))
        for i in range(len(w)):
            if dt[i] < 0. or tau[i] <= 0. or sigma2[i] < 0.:
                raise ValueError('dt and variance must be non-negative; tau must be positive')
            velocity[i], displacement[i] = _ou_one(
                w[i], sigma2[i], tau[i], dt[i], noise[i], displacement_noise[i], drift[i])
        return velocity, displacement

    @njit(cache=True)
    def vertical_counts_3d(heights, z, y, x, include_equal):
        counts = np.empty(len(z), dtype=np.intp)
        ascending = np.empty(len(z), dtype=np.bool_)
        for i in range(len(z)):
            asc = heights[-1, y[i], x[i]] > heights[0, y[i], x[i]]
            ascending[i] = asc
            left, right = 0, heights.shape[0]
            while left < right:
                mid = (left + right) // 2
                value = heights[mid, y[i], x[i]]
                before = value < z[i] if asc else value > z[i]
                if include_equal and value == z[i]:
                    before = True
                if before:
                    left = mid + 1
                else:
                    right = mid
            counts[i] = left
        return counts, ascending

    @njit(cache=True)
    def vertical_counts_2d(heights, z, columns, include_equal):
        counts = np.empty(len(z), dtype=np.intp)
        ascending = np.empty(len(z), dtype=np.bool_)
        for i in range(len(z)):
            asc = heights[-1, columns[i]] > heights[0, columns[i]]
            ascending[i] = asc
            left, right = 0, heights.shape[0]
            while left < right:
                mid = (left + right) // 2
                value = heights[mid, columns[i]]
                before = value < z[i] if asc else value > z[i]
                if include_equal and value == z[i]:
                    before = True
                if before:
                    left = mid + 1
                else:
                    right = mid
            counts[i] = left
        return counts, ascending

    @njit(cache=True, inline='always')
    def _axis_exit_fraction(start, delta, lower, upper):
        """Clip one axis independently, allowing integer or floating bounds."""
        if start < lower or start > upper:
            return 0.
        if delta == 0.:
            return 1.
        boundary = upper if delta > 0. else lower
        return min(1., max((boundary - start) / delta, 0.))

    @njit(cache=True)
    def _accumulate_one(grid, lat0, lon0, z0, lat1, lon1, z1, weights,
                        layer, ztop, latmin, latmax, lonmin, lonmax, dy, dx):
        dlat, dlon, dz = lat1 - lat0, lon1 - lon0, z1 - z0
        # A loop over axis tuples cannot compile when their bound types differ
        # (e.g. integer lat/lon bounds and a floating model top).
        leave = min(_axis_exit_fraction(lat0, dlat, latmin, latmax),
                    _axis_exit_fraction(lon0, dlon, lonmin, lonmax),
                    _axis_exit_fraction(z0, dz, 0., ztop))
        exit_fraction = leave
        enter = 0.
        if dz < 0.:
            enter = max(enter, (layer - z0) / dz)
        elif dz > 0.:
            leave = min(leave, (layer - z0) / dz)
        elif z0 > layer:
            leave = 0.
        enter, leave = max(enter, 0.), max(leave, 0.)
        while enter < leave:
            probe = enter + min(1e-8, (leave - enter) / 2.)
            plat = np.nextafter(lat0 + dlat * probe, -np.inf if dlat < 0. else np.inf)
            plon = np.nextafter(lon0 + dlon * probe, -np.inf if dlon < 0. else np.inf)
            yy = min(max(int(math.floor((plat - latmin) / dy)), 0), grid.shape[0] - 1)
            xx = min(max(int(math.floor((plon - lonmin) / dx)), 0), grid.shape[1] - 1)
            edge_y = latmin + (yy + (dlat >= 0.)) * dy
            edge_x = lonmin + (xx + (dlon >= 0.)) * dx
            ty = (edge_y - lat0) / dlat if dlat != 0. else np.inf
            tx = (edge_x - lon0) / dlon if dlon != 0. else np.inf
            end = min(leave, min(tx, ty))
            end = max(end, min(leave, enter + 1e-12))
            grid[yy, xx] += weights * (end - enter)
            enter = end
        return exit_fraction

    @njit(cache=True)
    def accumulate_segments(grid, lat0, lon0, z0, lat1, lon1, z1, weights,
                            layer, ztop, latmin, latmax, lonmin, lonmax, dy, dx):
        exits = np.empty(len(z0))
        for i in range(len(z0)):
            exits[i] = _accumulate_one(
                grid, lat0[i], lon0[i], z0[i], lat1[i], lon1[i], z1[i], weights[i],
                layer, ztop, latmin, latmax, lonmin, lonmax, dy, dx)
        return exits

    @njit(cache=True)
    def nearest_levels(heights, z, y, x):
        counts, _ = vertical_counts_3d(heights, z, y, x, False)
        result = np.empty(len(z), dtype=np.intp)
        for i in range(len(z)):
            a = min(max(counts[i] - 1, 0), max(heights.shape[0] - 2, 0))
            b = min(a + 1, heights.shape[0] - 1)
            result[i] = a if abs(heights[a, y[i], x[i]] - z[i]) <= abs(heights[b, y[i], x[i]] - z[i]) else b
        return result

    @njit(cache=True)
    def _record_one(grid, lat0, lon0, raw0, lat1, lon1, raw1, seconds, rate,
                    layer, ztop, latmin, latmax, lonmin, lonmax, dy, dx):
        if seconds <= 0.:
            return True
        if raw0 * raw1 < 0.:
            fraction = min(max(-raw0 / (raw1 - raw0), 0.), 1.)
            latb, lonb = lat0 + fraction * (lat1 - lat0), lon0 + fraction * (lon1 - lon0)
            first = _accumulate_one(grid, lat0, lon0, abs(raw0), latb, lonb, 0.,
                                    seconds * fraction * rate, layer, ztop,
                                    latmin, latmax, lonmin, lonmax, dy, dx)
            if first < 1.:
                return False
            return _accumulate_one(grid, latb, lonb, 0., lat1, lon1, abs(raw1),
                                   seconds * (1. - fraction) * rate, layer, ztop,
                                   latmin, latmax, lonmin, lonmax, dy, dx) >= 1.
        return _accumulate_one(grid, lat0, lon0, abs(raw0), lat1, lon1, abs(raw1),
                               seconds * rate, layer, ztop,
                               latmin, latmax, lonmin, lonmax, dy, dx) >= 1.

    @njit(cache=True)
    def finish_particles(grid, lon, lat, z, newlon, newlat, unew, vnew, wnew, dz,
                         wm, h, below, above, step, density, released, layer, ztop,
                         latmin, latmax, lonmin, lonmax, dy, dx, pending,
                         all_lon, all_lat, all_z, all_u, all_v, all_w, clocks, survivors, interval):
        next_pending = np.empty(len(pending), dtype=pending.dtype)
        count = 0
        for i in range(len(z)):
            interface = h[i] if np.isfinite(h[i]) and h[i] > 0. else np.inf
            raw = z[i] + dz[i]
            upward = z[i] <= interface and raw > interface
            downward = z[i] >= interface and raw < interface
            fraction = 1.
            if upward or downward:
                incident = dz[i] / step[i]
                sin = max(below[i] if upward else above[i], 1e-6)
                sout = max(above[i] if upward else below[i], 1e-6)
                mapped2 = sout**2 * ((incident / sin)**2 + np.log((sout / sin)**2))
                outgoing = -incident
                if mapped2 >= 0.:
                    outgoing = math.sqrt(mapped2) * (1. if upward else -1.)
                crossing = (interface - z[i]) / incident
                raw = interface + outgoing * max(step[i] - crossing, 0.)
                if mapped2 >= 0.:
                    ratio = above[i] / below[i] if incident > 0. else below[i] / above[i]
                    wnew[i] = outgoing + (wnew[i] - incident) * ratio
                else:
                    wnew[i] = -wnew[i]
                fraction = min(max((h[i] - z[i]) / dz[i], 0.), 1.)
            raw -= wm[i] * step[i]
            latb = lat[i] + fraction * (newlat[i] - lat[i])
            lonb = lon[i] + fraction * (newlon[i] - lon[i])
            rawb = h[i] - wm[i] * step[i] * fraction if upward or downward else raw
            rate = .029 / (layer * density[i] * released)
            alive = _record_one(grid, lat[i], lon[i], z[i], latb, lonb, rawb,
                                step[i] * fraction, rate, layer, ztop,
                                latmin, latmax, lonmin, lonmax, dy, dx)
            if alive and (upward or downward):
                alive = _record_one(grid, latb, lonb, rawb, newlat[i], newlon[i], raw,
                                    step[i] * (1. - fraction), rate, layer, ztop,
                                    latmin, latmax, lonmin, lonmax, dy, dx)
            if raw < 0.:
                wnew[i] = -wnew[i]
            j = pending[i]
            all_lon[j], all_lat[j], all_z[j] = newlon[i], newlat[i], abs(raw)
            all_u[j], all_v[j], all_w[j] = unew[i], vnew[i], wnew[i]
            clocks[j] = min(interval, clocks[j] + step[i])
            survivors[j] = survivors[j] and alive
            if survivors[j] and clocks[j] < interval:
                next_pending[count] = j
                count += 1
        return next_pending[:count]
