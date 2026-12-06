import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

torch.manual_seed(0)
DEVICE = triton.runtime.driver.active.get_active_torch_device()


def attention_naive(q, k, v, causal=False, sm_scale=None):
    """Reference attention: materializes the full (N, N) score matrix.

    q, k, v: (B, H, N, d). Matmuls run in the input dtype, softmax in fp32.
    Pass fp32 inputs to get an accurate reference for testing.
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    s = (q @ k.transpose(-2, -1)) * sm_scale
    if causal:
        n = q.shape[-2]
        future = torch.triu(
            torch.ones(n, n, device=q.device, dtype=torch.bool), diagonal=1
        )
        s = s.masked_fill(future, float("-inf"))
    p = torch.softmax(s.float(), dim=-1).to(q.dtype)
    return p @ v


# Triton tries each config the first time it sees a new (N_CTX, HEAD_DIM, CAUSAL)
# and caches the fastest. Configs that don't fit in shared memory/registers on the
# current GPU are skipped automatically.
# BLOCK_M >= BLOCK_N keeps the causal loop simple (see the note in the kernel).
_configs = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=w, num_stages=s)
    for bm, bn, w, s in [
        (64, 32, 4, 2),
        (64, 64, 4, 2),
        (64, 64, 4, 3),
        (128, 32, 4, 3),
        (128, 64, 4, 3),
        (128, 64, 8, 3),
        (128, 128, 8, 2),
    ]
]


@triton.autotune(configs=_configs, key=["N_CTX", "HEAD_DIM", "CAUSAL"])
@triton.jit
def _attn_fwd_kernel(
    Q, K, V, O, L,
    sm_scale,
    stride_qz, stride_qh, stride_qm, stride_qd,
    stride_kz, stride_kh, stride_kn, stride_kd,
    stride_vz, stride_vh, stride_vn, stride_vd,
    stride_oz, stride_oh, stride_om, stride_od,
    H,
    N_CTX,
    HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):  # fmt: skip
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    q_base = Q + off_z * stride_qz + off_h * stride_qh
    k_base = K + off_z * stride_kz + off_h * stride_kh
    v_base = V + off_z * stride_vz + off_h * stride_vh
    o_base = O + off_z * stride_oz + off_h * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)  # (BLOCK_M, HEAD_DIM)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # work in base 2: exp(x) = exp2(x * log2(e)), and exp2 is a single fast GPU
    # instruction. Fold log2(e) into the scale so it costs nothing per element.
    qk_scale = sm_scale * 1.4426950408889634

    # causal: query row i only sees keys j <= i, so key blocks past the end of
    # this query block are fully masked. Skip them: this halves the work.
    # Note: the first key block (keys 0..BLOCK_N-1) always contains a visible key
    # for every row, so m_i is finite after it and exp2(m_i - m_new) never sees
    # (-inf) - (-inf) = nan in later, partly or fully masked blocks.
    if CAUSAL:
        hi = tl.minimum(N_CTX, (start_m + 1) * BLOCK_M)
    else:
        hi = N_CTX

    for start_n in range(0, hi, BLOCK_N):
        cur_n = start_n + offs_n

        # load K^T directly: index d along rows and n along columns, so the
        # result is (HEAD_DIM, BLOCK_N) and q @ k needs no transpose
        k_ptrs = k_base + offs_d[:, None] * stride_kd + cur_n[None, :] * stride_kn
        k = tl.load(k_ptrs, mask=cur_n[None, :] < N_CTX, other=0.0)

        qk = tl.dot(q, k) * qk_scale

        mask = cur_n[None, :] < N_CTX
        if CAUSAL:
            mask = mask & (offs_m[:, None] >= cur_n[None, :])
        qk = tl.where(mask, qk, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])  # (BLOCK_M, BLOCK_N)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_ptrs = v_base + cur_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=cur_n[:, None] < N_CTX, other=0.0)

        # p goes to fp16/bf16 so tl.dot can use tensor cores; acc stays fp32
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc=acc)
        m_i = m_new

    acc = acc / l_i[:, None]

    o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N_CTX)

    # log-sum-exp in natural log, for the backward pass.
    # m_i and l_i are in base 2: L = ln(sum exp(s)) = (m_i + log2(l_i)) * ln(2)
    l_ptrs = L + off_hz * N_CTX + offs_m
    tl.store(
        l_ptrs, (m_i + tl.math.log2(l_i)) * 0.6931471805599453, mask=offs_m < N_CTX
    )


def flash_attention_forward(q, k, v, causal=False, sm_scale=None):
    """q, k, v: (B, H, N, d) fp16/bf16 on the GPU. Returns (O, L).

    O: (B, H, N, d), same dtype as q. L: (B, H, N) fp32 log-sum-exp of each score row.
    """
    assert q.shape == k.shape == v.shape, (
        "expected q, k, v of the same shape (B, H, N, d)"
    )
    assert q.device == DEVICE
    B, H, N, D = q.shape
    # tl.arange needs a power of 2, tl.dot needs >= 16
    assert D in (16, 32, 64, 128, 256), f"unsupported head dim {D}"
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)

    o = torch.empty_like(q)
    lse = torch.empty((B, H, N), device=q.device, dtype=torch.float32)

    def grid(meta):
        return (triton.cdiv(N, meta["BLOCK_M"]), B * H)

    _attn_fwd_kernel[grid](
        q, k, v, o, lse,
        sm_scale,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        H,
        N,
        HEAD_DIM=D,
        CAUSAL=causal,
    )  # fmt: skip
    return o, lse


def attention(q, k, v, causal=False, sm_scale=None):
    return flash_attention_forward(q, k, v, causal=causal, sm_scale=sm_scale)[0]


def test_attention(
    B, H, N, D, causal=False, dtype=torch.float16, atol=1e-2, rtol=1e-2, device=DEVICE
):
    q = torch.randn(B, H, N, D, device=device, dtype=dtype)
    k = torch.randn(B, H, N, D, device=device, dtype=dtype)
    v = torch.randn(B, H, N, D, device=device, dtype=dtype)

    o, lse = flash_attention_forward(q, k, v, causal=causal)

    # accurate reference: same inputs, calculated in fp32
    o_ref = attention_naive(q.float(), k.float(), v.float(), causal=causal)
    torch.testing.assert_close(o.float(), o_ref, atol=atol, rtol=rtol)

    o_sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    torch.testing.assert_close(o, o_sdpa, atol=atol, rtol=rtol)

    s = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(D)
    if causal:
        future = torch.triu(
            torch.ones(N, N, device=device, dtype=torch.bool), diagonal=1
        )
        s = s.masked_fill(future, float("-inf"))
    torch.testing.assert_close(lse, torch.logsumexp(s, dim=-1), atol=1e-3, rtol=1e-3)

    print(f"Numerical test passed B={B} H={H} N={N} D={D} causal={causal} {dtype}")


def test_attention_strided():
    # (B, N, H, D) layout transposed to (B, H, N, D): non-contiguous views,
    # the way q/k/v come out of a fused QKV projection
    B, N, H, D = 2, 300, 4, 64
    qkv = torch.randn(B, N, 3, H, D, device=DEVICE, dtype=torch.float16)
    q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
    assert not q.is_contiguous()
    o = attention(q, k, v, causal=True)
    o_ref = attention_naive(q.float(), k.float(), v.float(), causal=True)
    torch.testing.assert_close(o.float(), o_ref, atol=1e-2, rtol=1e-2)
    print("Strided test passed")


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
        plot_name=f"attention-fwd-B{BATCH}-H{N_HEADS}-d{HEAD_DIM}-{'causal' if causal else 'full'}",
        args={"causal": causal},
    )
    for causal in (False, True)
]


@triton.testing.perf_report(_bench_configs)
def benchmark(N, provider, causal):
    dtype = torch.float16
    q = torch.randn(BATCH, N_HEADS, N, HEAD_DIM, device=DEVICE, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    if provider == "triton":
        fn = lambda: attention(q, k, v, causal=causal)  # noqa: E731
    if provider == "sdpa":
        fn = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal)  # noqa: E731
    if provider == "naive":
        fn = lambda: attention_naive(q, k, v, causal=causal)  # noqa: E731

    try:
        ms = triton.testing.do_bench(fn)
    except torch.OutOfMemoryError:
        # naive needs B*H*N*N scores in memory; that runs out first
        torch.cuda.empty_cache()
        return float("nan")

    # two matmuls (Q K^T and P V), each 2 * N * N * d flops per head
    flops = 4 * BATCH * N_HEADS * N * N * HEAD_DIM
    if causal:
        flops /= 2  # only the lower triangle is calculated
    return flops / (ms * 1e-3) / 1e12


if __name__ == "__main__":
    for causal in (False, True):
        test_attention(1, 1, 128, 64, causal=causal)
        test_attention(
            2, 3, 1000, 64, causal=causal
        )  # N not a multiple of any block size
        test_attention(1, 2, 513, 32, causal=causal)
        test_attention(1, 2, 256, 128, causal=causal)
    if torch.cuda.get_device_capability()[0] >= 8:  # bf16 needs Ampere or newer
        test_attention(
            2, 3, 1000, 64, causal=True, dtype=torch.bfloat16, atol=2e-2, rtol=2e-2
        )
    test_attention_strided()
    benchmark.run(print_data=True, show_plots=True)
