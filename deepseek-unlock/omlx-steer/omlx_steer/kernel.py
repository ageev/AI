"""Row-masked directional projection: y_i <- y_i - alpha_i * R_i^T (R_i y_i).

Rows without directions or with alpha 0 (stock rows in a mixed batch) are
returned bit for bit. One threadgroup projects one token, one dispatch per writer.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

_SOURCE = r"""
    const uint token = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = token / tokens_per_row[0];
    const float a = alpha[row];
    const device T* in = y + (size_t)token * D;
    device T* res = out + (size_t)token * D;
    if (a == 0.0f) {
        for (uint d = tid; d < D; d += TPG) res[d] = in[d];
        return;
    }
    const device float* r = directions + (size_t)row * K * D;
    float part[K];
    for (int k = 0; k < K; ++k) part[k] = 0.0f;
    for (uint d = tid; d < D; d += TPG) {
        const float v = float(in[d]);
        for (int k = 0; k < K; ++k) part[k] = fma(v, r[k * D + d], part[k]);
    }
    threadgroup float sums[TPG / 32][K];
    threadgroup float coef[K];
    for (int k = 0; k < K; ++k) {
        const float s = simd_sum(part[k]);
        if (lane == 0) sums[sg][k] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < K) {
        float total = 0.0f;
        for (uint i = 0; i < TPG / 32; ++i) total += sums[i][tid];
        coef[tid] = a * total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < D; d += TPG) {
        float v = float(in[d]);
        for (int k = 0; k < K; ++k) v = fma(-coef[k], r[k * D + d], v);
        res[d] = T(v);
    }
"""

_TPG = 256


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="omlx_steer_project",
        input_names=["y", "directions", "alpha", "tokens_per_row"],
        output_names=["out"],
        source=_SOURCE,
    )


def _stack(dirs, width):
    """[n, K, D] float32 from per-row [k_i, D] arrays; missing rows are zero."""
    k = max(d.shape[0] for d in dirs if d is not None)
    rows = [mx.zeros((k, width)) if d is None else d for d in dirs]
    return mx.stack([mx.pad(d, [(0, k - d.shape[0]), (0, 0)]) for d in rows])


def project(y, dirs, alphas):
    """Project rows of ``y`` (shape [n, ..., D]); ``dirs[i]`` / ``alphas[i]`` per row i."""
    if all(d is None or a == 0.0 for d, a in zip(dirs, alphas)):
        return y
    width = y.shape[-1]
    tokens = y.size // width
    # The kernel strides the directions by the activation width and the rows by
    # tokens / n: any mismatch would read a neighbour's directions.
    if any(d is not None and d.shape[-1] != width for d in dirs):
        raise ValueError(f"directions do not have the activation width {width}")
    if tokens % len(dirs):
        raise ValueError(f"{tokens} tokens do not split into {len(dirs)} rows")
    directions = _stack(dirs, width)
    alpha = [0.0 if d is None else a for d, a in zip(dirs, alphas)]
    # The row length is an input: as a template argument every new prompt length
    # would compile another kernel (about 40 ms each).
    return _kernel()(
        inputs=[
            mx.contiguous(y.reshape(tokens, width)),
            directions,
            mx.array(alpha, mx.float32),
            mx.array([tokens // len(dirs)], mx.uint32),
        ],
        template=[("T", y.dtype), ("D", width), ("K", directions.shape[1]), ("TPG", _TPG)],
        grid=(tokens * _TPG, 1, 1),
        threadgroup=(_TPG, 1, 1),
        output_shapes=[(tokens, width)],
        output_dtypes=[y.dtype],
    )[0].reshape(y.shape)
