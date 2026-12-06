import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from flash_attention.attention import attention_naive, flash_attention_forward

torch.manual_seed(0)
DEVICE = triton.runtime.driver.active.get_active_torch_device()

# fixed block sizes for all three kernels, to keep things simple
BLOCK_M = 64
BLOCK_N = 64
# Triton prefetches the next loop iterations' loads into shared memory while the
# current one calculates ("pipelining"). The default of 3 buffered iterations needs
# ~105 KB for HEAD_DIM=128, over the ~99 KB limit on many GPUs. 2 fits.
NUM_STAGES = 2


@triton.jit
def _attn_bwd_preprocess(
    O, DO, Delta,
    N_CTX,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):  # fmt: skip
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask = offs_m[:, None] < N_CTX

    base = off_hz * N_CTX * HEAD_DIM
    ptrs = base + offs_m[:, None] * HEAD_DIM + offs_d[None, :]
    o = tl.load(O + ptrs, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(DO + ptrs, mask=mask, other=0.0).to(tl.float32)

    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + off_hz * N_CTX + offs_m, delta, mask=offs_m < N_CTX)


@triton.jit
def _attn_bwd_dkdv(
    Q, K, V, DO, L, Delta, DK, DV,
    sm_scale,
    N_CTX,
    HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):  # fmt: skip
    start_n = tl.program_id(0)
    off_hz = tl.program_id(1)

    base = off_hz * N_CTX * HEAD_DIM
    Q += base
    K += base
    V += base
    DO += base
    DK += base
    DV += base
    L += off_hz * N_CTX
    Delta += off_hz * N_CTX

    offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    kv_ptrs = offs_n[:, None] * HEAD_DIM + offs_d[None, :]
    kv_mask = offs_n[:, None] < N_CTX
    k = tl.load(K + kv_ptrs, mask=kv_mask, other=0.0)  # (BLOCK_N, HEAD_DIM)
    v = tl.load(V + kv_ptrs, mask=kv_mask, other=0.0)  # (BLOCK_N, HEAD_DIM)

    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    # causal: query i only attended to keys j <= i, so queries before this key
    # block never saw these keys and contribute nothing. Start at the first
    # query row that can see them.
    if CAUSAL:
        lo = start_n * BLOCK_N
    else:
        lo = 0

    # dK and dV sum over ALL query rows, so loop over every query block
    for start_m in range(lo, N_CTX, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        q_ptrs = offs_m[:, None] * HEAD_DIM + offs_d[None, :]
        q_mask = offs_m[:, None] < N_CTX
        q = tl.load(Q + q_ptrs, mask=q_mask, other=0.0)  # (BLOCK_M, HEAD_DIM)
        do = tl.load(DO + q_ptrs, mask=q_mask, other=0.0)  # (BLOCK_M, HEAD_DIM)
        lse = tl.load(L + offs_m, mask=offs_m < N_CTX, other=0.0)  # (BLOCK_M,)
        delta = tl.load(Delta + offs_m, mask=offs_m < N_CTX, other=0.0)  # (BLOCK_M,)

        s = tl.dot(q, tl.trans(k)) * sm_scale  # (BLOCK_M, BLOCK_N)
        p = tl.exp(s - lse[:, None])

        # padding rows/cols load zeros, which still give p != 0, so zero them
        # out along with future keys
        mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)
        if CAUSAL:
            mask = mask & (offs_m[:, None] >= offs_n[None, :])
        p = tl.where(mask, p, 0.0)

        dv += tl.dot(tl.trans(p).to(do.dtype), do)

        dp = tl.dot(do, tl.trans(v))  # (BLOCK_M, BLOCK_N)
        ds = p * (dp - delta[:, None])

        # sm_scale is applied once after the loop, not per block
        dk += tl.dot(tl.trans(ds).to(q.dtype), q)

    dk *= sm_scale
    tl.store(DK + kv_ptrs, dk.to(DK.dtype.element_ty), mask=kv_mask)
    tl.store(DV + kv_ptrs, dv.to(DV.dtype.element_ty), mask=kv_mask)


@triton.jit
def _attn_bwd_dq(
    Q, K, V, DO, L, Delta, DQ,
    sm_scale,
    N_CTX,
    HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):  # fmt: skip
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    base = off_hz * N_CTX * HEAD_DIM
    Q += base
    K += base
    V += base
    DO += base
    DQ += base
    L += off_hz * N_CTX
    Delta += off_hz * N_CTX

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = offs_m[:, None] * HEAD_DIM + offs_d[None, :]
    q_mask = offs_m[:, None] < N_CTX
    q = tl.load(Q + q_ptrs, mask=q_mask, other=0.0)  # (BLOCK_M, HEAD_DIM)
    do = tl.load(DO + q_ptrs, mask=q_mask, other=0.0)  # (BLOCK_M, HEAD_DIM)
    lse = tl.load(L + offs_m, mask=offs_m < N_CTX, other=0.0)  # (BLOCK_M,)
    delta = tl.load(Delta + offs_m, mask=offs_m < N_CTX, other=0.0)  # (BLOCK_M,)

    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # causal: keys after the last query row of this block are never seen
    if CAUSAL:
        hi = tl.minimum(N_CTX, (start_m + 1) * BLOCK_M)
    else:
        hi = N_CTX

    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_ptrs = offs_n[:, None] * HEAD_DIM + offs_d[None, :]
        kv_mask = offs_n[:, None] < N_CTX
        k = tl.load(K + kv_ptrs, mask=kv_mask, other=0.0)  # (BLOCK_N, HEAD_DIM)
        v = tl.load(V + kv_ptrs, mask=kv_mask, other=0.0)  # (BLOCK_N, HEAD_DIM)

        # recalculate P and dS for this block, exactly as in the dK/dV kernel
        s = tl.dot(q, tl.trans(k)) * sm_scale
        p = tl.exp(s - lse[:, None])
        mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)
        if CAUSAL:
            mask = mask & (offs_m[:, None] >= offs_n[None, :])
        p = tl.where(mask, p, 0.0)

        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])

        # sm_scale is applied once after the loop, not per block
        dq += tl.dot(ds.to(k.dtype), k)

    dq *= sm_scale
    tl.store(DQ + q_ptrs, dq.to(DQ.dtype.element_ty), mask=q_mask)


def flash_attention_backward(do, q, k, v, o, lse, causal, sm_scale):
    """Gradients of attention. All tensors (B, H, N, d) except lse: (B, H, N)."""
    # contiguous (B, H, N, d): lets the kernels use plain n * d + col indexing
    q, k, v, o, do = (t.contiguous() for t in (q, k, v, o, do))
    B, H, N, D = q.shape
    assert D in (16, 32, 64, 128), f"unsupported head dim {D}"

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    delta = torch.empty_like(lse)

    grid_m = (triton.cdiv(N, BLOCK_M), B * H)
    _attn_bwd_preprocess[grid_m](o, do, delta, N, HEAD_DIM=D, BLOCK_M=BLOCK_M)

    grid_n = (triton.cdiv(N, BLOCK_N), B * H)
    _attn_bwd_dkdv[grid_n](
        q, k, v, do, lse, delta, dk, dv,
        sm_scale, N,
        HEAD_DIM=D, CAUSAL=causal, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_stages=NUM_STAGES,
    )  # fmt: skip

    _attn_bwd_dq[grid_m](
        q, k, v, do, lse, delta, dq,
        sm_scale, N,
        HEAD_DIM=D, CAUSAL=causal, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_stages=NUM_STAGES,
    )  # fmt: skip

    return dq, dk, dv


class FlashAttention(torch.autograd.Function):
    """Connects our forward and backward kernels to PyTorch autograd."""

    @staticmethod
    def forward(ctx, q, k, v, causal, sm_scale):
        o, lse = flash_attention_forward(q, k, v, causal=causal, sm_scale=sm_scale)
        # O(N) memory: inputs, output and one float per row. No (N, N) P matrix.
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.causal = causal
        ctx.sm_scale = sm_scale
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = flash_attention_backward(
            do, q, k, v, o, lse, ctx.causal, ctx.sm_scale
        )
        # one gradient per forward input; causal and sm_scale aren't tensors
        return dq, dk, dv, None, None


def flash_attention(q, k, v, causal=False, sm_scale=None):
    """Flash attention with gradients. q, k, v: (B, H, N, d) fp16/bf16."""
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    return FlashAttention.apply(q, k, v, causal, sm_scale)


def test_attention_backward(
    B, H, N, D, causal=False, dtype=torch.float16, atol=2e-2, rtol=2e-2, device=DEVICE
):
    q = torch.randn(B, H, N, D, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(B, H, N, D, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(B, H, N, D, device=device, dtype=dtype, requires_grad=True)
    do = torch.randn(B, H, N, D, device=device, dtype=dtype)

    o = flash_attention(q, k, v, causal=causal)
    o.backward(do)
    dq, dk, dv = q.grad, k.grad, v.grad

    # fp32 reference, so the measured error is ours and not the reference's
    q32, k32, v32 = (t.detach().float().requires_grad_() for t in (q, k, v))
    o_ref = attention_naive(q32, k32, v32, causal=causal)
    o_ref.backward(do.float())

    torch.testing.assert_close(o.float(), o_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(dv.float(), v32.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(dk.float(), k32.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(dq.float(), q32.grad, atol=atol, rtol=rtol)
    print(f"Backward test passed B={B} H={H} N={N} D={D} causal={causal} {dtype}")


BATCH, N_HEADS, HEAD_DIM = 4, 8, 64

_bench_configs = [
    triton.testing.Benchmark(
        x_names=["N"],
        x_vals=[2**i for i in range(9, 15)],
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "sdpa", "naive"],
        line_names=["Flash (Triton)", "Torch SDPA", "Naive"],
        styles=[("blue", "-"), ("green", "-"), ("red", "--")],
        ylabel="TFLOPS",
        plot_name=f"attention-bwd-B{BATCH}-H{N_HEADS}-d{HEAD_DIM}-{'causal' if causal else 'full'}",
        args={"causal": causal},
    )
    for causal in (False, True)
]


@triton.testing.perf_report(_bench_configs)
def benchmark(N, provider, causal):
    """Times the backward pass only."""
    dtype = torch.float16
    q = torch.randn(
        BATCH, N_HEADS, N, HEAD_DIM, device=DEVICE, dtype=dtype, requires_grad=True
    )
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)

    if provider == "triton":
        fwd = lambda: flash_attention(q, k, v, causal=causal)  # noqa: E731
    if provider == "sdpa":
        fwd = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal)  # noqa: E731
    if provider == "naive":
        fwd = lambda: attention_naive(q, k, v, causal=causal)  # noqa: E731

    try:
        o = fwd()
        do = torch.randn_like(o)
        # retain_graph so we can call backward repeatedly on the same forward;
        # grad_to_none resets .grad between runs instead of accumulating
        ms = triton.testing.do_bench(
            lambda: o.backward(do, retain_graph=True), grad_to_none=[q, k, v]
        )
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return float("nan")

    # backward does 5 matmuls of the forward's size (2 in the forward):
    # recalculate S, dV, dP, dK, dQ -> 2.5x the forward's flops
    flops = 2.5 * 4 * BATCH * N_HEADS * N * N * HEAD_DIM
    if causal:
        flops /= 2
    return flops / (ms * 1e-3) / 1e12


if __name__ == "__main__":
    for causal in (False, True):
        test_attention_backward(1, 1, 128, 64, causal=causal)
        test_attention_backward(
            2, 3, 1000, 64, causal=causal
        )  # N not a multiple of the block
        test_attention_backward(1, 2, 513, 32, causal=causal)
        test_attention_backward(1, 2, 256, 128, causal=causal)
    if torch.cuda.get_device_capability()[0] >= 8:  # bf16 needs Ampere or newer
        test_attention_backward(
            2, 3, 1000, 64, causal=True, dtype=torch.bfloat16, atol=5e-2, rtol=5e-2
        )
    benchmark.run(print_data=True, show_plots=True)
