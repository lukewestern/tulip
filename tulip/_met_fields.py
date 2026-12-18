"""Indexed meteorological fields, avoiding unused full-domain calculations."""

import numpy as np


class IndexedField:
    """An array-shaped calculation evaluated only at requested indices."""

    _is_indexed_field = True

    def __init__(self, shape, getter, dtype=np.float32, cache_columns=False):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = np.dtype(dtype)
        self._getter = getter
        self._cached = np.empty(shape, dtype=self.dtype) if cache_columns else None
        self._valid = np.zeros(shape[1:], dtype=bool) if cache_columns else None

    def __getitem__(self, key):
        if (self._cached is not None and isinstance(key, tuple) and len(key) == 3
                and not isinstance(key[1], slice) and not isinstance(key[2], slice)):
            y, x = np.broadcast_arrays(key[1], key[2])
            missing = ~self._valid[y, x]
            if np.any(missing):
                flat = np.unique((y * self.shape[2] + x)[missing])
                yy, xx = flat // self.shape[2], flat % self.shape[2]
                columns = (slice(None), yy, xx)
                self._cached[columns] = self._getter(columns)
                self._valid[yy, xx] = True
            return self._cached[key]
        return np.asarray(self._getter(key), dtype=self.dtype)

    def __array__(self, dtype=None, copy=None):
        result = np.asarray(self[tuple(slice(None) for _ in self.shape)], dtype=dtype)
        return result.copy() if copy else result


def as_grid(field):
    """Keep indexed fields lazy; accept NumPy and xarray grids as before."""
    if getattr(field, '_is_indexed_field', False):
        return field
    return np.asarray(field.values if hasattr(field, 'values') else field)


class PointVerticalVelocity:
    """The native-level chain rule, cached only at visited grid points.

    The stencils reproduce ``np.gradient(..., edge_order=1)`` including
    nonuniform coordinates, singleton dimensions and geographic metrics.
    Instances belong to one frozen meteorology interval.
    """

    def __init__(self, fields, height_tendency, pressure_tendency, lat, lon):
        self.u, self.v, self.omega, _, self.height, self.pressure = fields[:6]
        self.zt, self.pt = height_tendency, pressure_tendency
        self.shape = self.height.shape
        self.lat = np.deg2rad(lat)
        self.lon = np.deg2rad(lon)
        self._stencils = [self._stencil(c) for c in (self.lat, self.lon)]
        self.values = np.empty(self.shape, dtype=float)
        self.valid = np.zeros(self.shape, dtype=bool)

    @staticmethod
    def _stencil(coords):
        delta = np.diff(coords)
        if len(coords) < 3 or np.all(delta == delta[0]):
            return None
        d1, d2 = delta[:-1], delta[1:]
        return (-d2 / (d1 * (d1 + d2)), (d2 - d1) / (d1 * d2),
                d1 / (d2 * (d1 + d2)))

    def _gradient(self, field, k, y, x, axis):
        coords = self.lat if axis == 1 else self.lon
        q = y if axis == 1 else x
        if len(coords) == 1:
            return np.zeros(k.shape)
        qm, qp = np.maximum(q - 1, 0), np.minimum(q + 1, len(coords) - 1)
        if axis == 1:
            before, after = field[k, qm, x], field[k, qp, x]
        else:
            before, after = field[k, y, qm], field[k, y, qp]
        before, after = before.astype(float), after.astype(float)
        result = (after - before) / (coords[qp] - coords[qm])
        stencil = self._stencils[axis - 1]
        if stencil is not None:
            interior = (q > 0) & (q < len(coords) - 1)
            ids = q[interior] - 1
            center = field[k[interior], y[interior], x[interior]].astype(float)
            a, b, c = stencil
            result[interior] = (a[ids] * before[interior] + b[ids] * center
                                + c[ids] * after[interior])
        if axis == 1:
            return result / 6371000.
        return result / (6371000. * np.cos(self.lat[y]))

    def __getitem__(self, key):
        k, y, x = np.broadcast_arrays(*key)
        missing = ~self.valid[k, y, x]
        if np.any(missing):
            flat = np.unique(np.ravel_multi_index(
                (k[missing], y[missing], x[missing]), self.shape))
            kk, yy, xx = np.unravel_index(flat, self.shape)
            km, kp = np.maximum(kk - 1, 0), np.minimum(kk + 1, self.shape[0] - 1)
            dp = self.pressure[kp, yy, xx].astype(float) - self.pressure[km, yy, xx]
            zp = np.divide(self.height[kp, yy, xx].astype(float) - self.height[km, yy, xx],
                           dp, out=np.zeros_like(dp), where=np.abs(dp) > 1e-8)
            zx = self._gradient(self.height, kk, yy, xx, 2)
            zy = self._gradient(self.height, kk, yy, xx, 1)
            px = self._gradient(self.pressure, kk, yy, xx, 2)
            py = self._gradient(self.pressure, kk, yy, xx, 1)
            u, v = self.u[kk, yy, xx], self.v[kk, yy, xx]
            self.values[kk, yy, xx] = (
                self.zt[kk, yy, xx] + u * zx + v * zy
                + zp * (self.omega[kk, yy, xx] - self.pt[kk, yy, xx] - u * px - v * py))
            self.valid[kk, yy, xx] = True
        return self.values[k, y, x]
