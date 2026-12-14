"""CPU cone-beam SART with one sequential update per view and XY L0 per sweep."""
from time import perf_counter

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix


@njit
def trace(source, direction, shape, voxel, indices, lengths):
    """Write intersection lengths for a ray in a centered XYZ grid."""
    enter, leave = 0.0, np.inf
    lower = -shape * (0.5 * voxel)
    for axis in range(3):
        lo = lower[axis]
        hi = -lo
        d = direction[axis]
        if abs(d) < 1e-12:
            if source[axis] < lo or source[axis] >= hi:
                return 0
        else:
            a = (lo - source[axis]) / d
            b = (hi - source[axis]) / d
            enter = max(enter, min(a, b))
            leave = min(leave, max(a, b))
    if enter >= leave - 1e-10:
        return 0
    cell = np.empty(3, np.int64)
    step = np.zeros(3, np.int64)
    crossing = np.full(3, np.inf)
    interval = np.full(3, np.inf)
    for axis in range(3):
        d = direction[axis]
        position = source[axis] + (enter + 1e-9) * d - lower[axis]
        cell[axis] = min(shape[axis] - 1, max(0, int(np.floor(position / voxel))))
        if abs(d) >= 1e-12:
            step[axis] = 1 if d > 0 else -1
            boundary = lower[axis] + (cell[axis] + (d > 0)) * voxel
            crossing[axis] = (boundary - source[axis]) / d
            interval[axis] = voxel / abs(d)
    count = 0
    while enter < leave - 1e-10:
        end = min(leave, crossing[0], crossing[1], crossing[2])
        if end > enter + 1e-10:
            indices[count] = (cell[2] * shape[1] + cell[1]) * shape[0] + cell[0]
            lengths[count] = end - enter
            count += 1
        if end >= leave - 1e-10:
            break
        for axis in range(3):
            if crossing[axis] <= end + 1e-10:
                cell[axis] += step[axis]
                if cell[axis] < 0 or cell[axis] >= shape[axis]:
                    return count
                crossing[axis] += interval[axis]
        enter = end
    return count


@njit
def trace_view(source, rays, shape, voxel, outside, outside_shape):
    max_segments = np.sum(shape)
    indices = np.empty(len(rays) * max_segments, np.int32)
    lengths = np.empty(len(indices), np.float32)
    offsets = np.zeros(len(rays) + 1, np.int32)
    background = np.zeros(len(rays), np.float32)
    bg_indices = np.empty(np.sum(outside_shape), np.int32)
    bg_lengths = np.empty(len(bg_indices), np.float32)
    cursor = 0
    for row in range(len(rays)):
        count = trace(source, rays[row], shape, voxel, indices[cursor:], lengths[cursor:])
        cursor += count
        offsets[row + 1] = cursor
        if count and len(outside):
            num = trace(source, rays[row], outside_shape, voxel, bg_indices, bg_lengths)
            for j in range(num):
                background[row] += bg_lengths[j] * outside[bg_indices[j]]
    return indices[:cursor].copy(), lengths[:cursor].copy(), offsets, background


def prepare_sart(g, data, volume_shape, voxel, outside=None):
    """Build a matched sparse cone-beam projector for each measured view."""
    from reconstruct_ji import pix

    shape = np.array(volume_shape[::-1])
    half_x, half_y, half_z = shape * voxel / 2
    x, y, z = np.meshgrid([-half_x, half_x], [-half_y, half_y], [-half_z, half_z])
    sin_t, cos_t = np.sin(g.tilt), np.cos(g.tilt)
    outside_shape = np.zeros(3, dtype=int) if outside is None else np.array(outside.shape[::-1])
    outside_flat = np.empty(0, np.float32) if outside is None else outside.ravel()
    views = []
    for i in range(g.n):
        theta = g.phase + i * g.step
        radial = np.array([np.cos(theta), np.sin(theta), 0.])
        tangent = np.array([-radial[1], radial[0], 0.])
        vertical = np.array([0., 0., 1.])
        source = g.R * radial + g.H * vertical
        rows, cols = pix(g, x * radial[0] + y * radial[1],
                         x * tangent[0] + y * tangent[1], z)
        rr, cc = np.mgrid[
            max(0, int(np.floor(rows.min()))):min(g.nv, int(np.ceil(rows.max())) + 1),
            max(0, int(np.floor(cols.min()))):min(g.nu, int(np.ceil(cols.max())) + 1),
        ]
        u = (cc.ravel() - (g.nu - 1) / 2) * g.du + g.col_offset
        up = ((g.nv - 1) / 2 - rr.ravel()) * g.dv + g.row_up_offset
        rays = (-g.sdd * (sin_t * radial + cos_t * vertical) +
                u[:, None] * tangent + up[:, None] * (-cos_t * radial + sin_t * vertical))
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        indices, lengths, ptr, background = trace_view(source, rays, shape, voxel,
                                                        outside_flat, outside_shape)
        matrix = csr_matrix((lengths, indices, ptr), shape=(rr.size, np.prod(shape)))
        row_sum = np.asarray(matrix.sum(axis=1)).ravel()
        col_sum = np.bincount(indices, weights=lengths, minlength=matrix.shape[1]).astype(np.float32)
        inv_row = np.divide(1, row_sum, out=np.zeros_like(row_sum), where=row_sum > 0)
        inv_col = np.divide(1, col_sum, out=np.zeros_like(col_sum), where=col_sum > 0)
        measured = data[i, rr.ravel(), cc.ravel()] - background
        views.append((matrix, matrix.T, measured, inv_row, inv_col))
        if (i + 1) % 100 == 0 or i + 1 == g.n:
            print(f"SART projector {i + 1}/{g.n}", flush=True)
    return views


def exterior_volume(path, geometry, roi_shape, voxel):
    """Zero the ROI in a centered, grid-aligned baseline used as exterior only."""
    source = np.load(path, mmap_mode="r", allow_pickle=False)
    native = geometry.du * geometry.sod / geometry.sdd
    expected_shape = (int(np.ceil(12 / native)),) + (int(np.ceil(50 / native)),) * 2
    difference = np.array(source.shape) - roi_shape if source.ndim == 3 else np.array([-1])
    if (not np.isclose(voxel, native) or source.shape != expected_shape or
            np.any(difference < 0) or np.any(difference % 2)):
        raise ValueError("SART exterior requires the original aligned baseline voxel grid")
    if not np.isfinite(source).all():
        raise ValueError("SART exterior has nonfinite voxel values")
    outside = np.array(source, dtype=np.float32, order="C")
    inside = tuple(slice(d // 2, d // 2 + n) for d, n in zip(difference, roi_shape))
    outside[inside] = 0
    return outside


def sart_l0(ref, views, k, max_iter, repeats, kappa, relaxation):
    from reconstruct_ji import l0_xy

    current = ref.copy()
    history = []
    round_times = []
    order = np.random.default_rng(0).permutation(len(views))
    stable = 0
    for i in range(max_iter):
        start = perf_counter()
        previous = current.copy()
        flat = current.ravel()
        for j in order:
            matrix, adjoint, data, rows, cols = views[j]
            residual = (data - matrix @ flat) * rows
            flat += relaxation * cols * (adjoint @ residual)
        current = l0_xy(current, k, kappa=kappa, repeats=repeats)
        change = float(np.abs(current - previous).sum(dtype=np.float64) /
                       max(np.abs(previous).sum(dtype=np.float64), np.finfo(np.float32).tiny))
        if not np.isfinite(change):
            raise FloatingPointError("SART-L0 produced nonfinite updates")
        history.append(change)
        round_times.append(perf_counter() - start)
        print(f"SART-L0 {i+1}: change {100*change:.3f}% ({round_times[-1]:.2f} s)", flush=True)
        stable = stable + 1 if change < .005 else 0
        if stable >= 3:
            break
    return current, history, round_times
