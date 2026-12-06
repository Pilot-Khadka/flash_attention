"""Online softmax: softmax over rows of any length, processed in blocks.

The fused softmax kernel (fused_softmax.py) loads a whole row on-chip at once, so
rows longer than ~64K columns don't fit. Online softmax (Milakov & Gimelshein, 2018)
walks the row in blocks and keeps two running statistics:

    m = max of everything seen so far
    l = sum of exp(x - m) over everything seen so far

When a new block arrives with a bigger max, the old sum was computed relative to
the old max, so it gets rescaled:

    m_new = max(m_old, max(block))
    l_new = l_old * exp(m_old - m_new) + sum(exp(block - m_new))

exp(m_old - m_new) <= 1 shrinks the old terms to be relative to the new max, since
exp(x - m_old) * exp(m_old - m_new) = exp(x - m_new).

After the last block, m and l are exactly the row max and denominator, and a second
pass writes y = exp(x - m) / l.

Flash attention uses the same rescaling, but on the output accumulator too
(acc = acc * exp(m_old - m_new) + P @ V), which removes the second pass.
"""

import torch
import triton
import triton.language as tl

from flash_attention.fused_softmax import softmax as fused_softmax

torch.manual_seed(0)
DEVICE = triton.runtime.driver.active.get_active_torch_device()


def online_softmax_reference(x: torch.Tensor, block_size: int = 128):
    """The algorithm in plain PyTorch, to read and step through.

    Processes all rows at once, but walks the columns block by block, exactly
    like the Triton kernel below does for each row.
    """
    M, N = x.shape
    x = x.float()

    # m starts at -inf so the first block's max always wins
    m = torch.full((M,), float("-inf"), device=x.device)
    l = torch.zeros(M, device=x.device)

    for start in range(0, N, block_size):
        block = x[:, start : start + block_size]
        m_new = torch.maximum(m, block.max(dim=1)[0])
        # first block: exp(-inf - m_new) = 0, so the empty l contributes nothing
        alpha = torch.exp(m - m_new)
        l = l * alpha + torch.exp(block - m_new[:, None]).sum(dim=1)
        m = m_new

    return torch.exp(x - m[:, None]) / l[:, None]


@triton.jit
def online_softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(axis=0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    output_row_start_ptr = output_ptr + row_idx * output_row_stride

    m = -float("inf")
    l = 0.0

    for start in range(0, n_cols, BLOCK_SIZE):
        col_offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols
        # -inf padding: doesn't change the max, and exp(-inf) = 0 adds nothing to l
        x = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float("inf"))
        x = x.to(tl.float32)

        m_new = tl.maximum(m, tl.max(x, axis=0))
        alpha = tl.exp(m - m_new)
        l = l * alpha + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new

    # multiply by 1/l: one division per row instead of one per element
    inv_l = 1.0 / l
    for start in range(0, n_cols, BLOCK_SIZE):
        col_offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols
        x = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float("inf"))
        y = tl.exp(x.to(tl.float32) - m) * inv_l
        tl.store(output_row_start_ptr + col_offsets, y, mask=mask)


def online_softmax(x: torch.Tensor, block_size: int = 1024):
    assert x.ndim == 2, "expected a 2D tensor (M, N)"
    assert x.device == DEVICE
    n_rows, n_cols = x.shape

    # no cap on n_cols: only BLOCK_SIZE elements are on-chip at a time.
    # short rows get a smaller block so it isn't mostly padding
    BLOCK_SIZE = min(block_size, triton.next_power_of_2(n_cols))
    num_warps = 4 if BLOCK_SIZE < 2048 else 8

    y = torch.empty_like(x)
    grid = (n_rows,)
    online_softmax_kernel[grid](
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return y


def test_online_softmax(
    size: tuple,
    dtype=torch.float32,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    device=DEVICE,
):
    x = torch.randn(size=size, device=device, dtype=dtype)
    y_torch = torch.softmax(x.float(), dim=1)

    y_triton = online_softmax(x)
    torch.testing.assert_close(y_triton.float(), y_torch, atol=atol, rtol=rtol)

    # the PyTorch reference loops in Python, so only check it on smaller inputs
    if x.numel() <= 2**22:
        y_ref = online_softmax_reference(x)
        torch.testing.assert_close(y_ref, y_torch, atol=atol, rtol=rtol)

    print(f"Numerical test passed {tuple(size)} {dtype}")


def test_online_softmax_rescale():
    # the max keeps growing block after block, so every block triggers a rescale
    # of l. a bug in alpha would show up here.
    x = torch.arange(10_000, device=DEVICE, dtype=torch.float32)[None, :] / 100
    torch.testing.assert_close(online_softmax(x, block_size=128), torch.softmax(x, dim=1))
    torch.testing.assert_close(online_softmax_reference(x, block_size=128), torch.softmax(x, dim=1))
    print("Rescale test passed")


def test_online_softmax_large_values():
    x = torch.tensor([[1000.0, 1001.0, 1002.0]], device=DEVICE)
    y = online_softmax(x)
    assert not torch.isnan(y).any()
    torch.testing.assert_close(y, torch.softmax(x, dim=1))
    print("Large-value test passed")


def test_online_softmax_strided():
    x = torch.randn(256, 3000, device=DEVICE)[:, :2500]
    torch.testing.assert_close(online_softmax(x), torch.softmax(x, dim=1))
    print("Strided test passed")


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["N"],
        x_vals=[2**i for i in range(10, 21)],
        x_log=True,
        line_arg="provider",
        line_vals=["online", "fused", "torch"],
        line_names=["Online (Triton)", "Fused single-block (Triton)", "Torch"],
        styles=[("blue", "-"), ("orange", "--"), ("green", "-")],
        ylabel="GB/s",
        plot_name="online-softmax-performance",
        # keep the total size fixed (2^24 elements = 64 MB in fp32), so long rows
        # mean fewer rows
        args={"total": 2**24},
    )
)
def benchmark(N, provider, total):
    M = total // N
    x = torch.randn(M, N, device=DEVICE, dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]

    if provider == "online":
        fn = lambda: online_softmax(x)  # noqa: E731
    if provider == "fused":
        if triton.next_power_of_2(N) > 65536:
            # the single-block kernel can't hold rows this long
            return float("nan"), float("nan"), float("nan")
        fn = lambda: fused_softmax(x)  # noqa: E731
    if provider == "torch":
        fn = lambda: torch.softmax(x, dim=1)  # noqa: E731

    median_ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=quantiles)

    # minimum traffic (read once + write once). online softmax actually reads
    # x twice, so its best case is ~2/3 of the fused kernel's GB/s
    bytes_moved = 2 * x.numel() * x.element_size()

    def to_gbps(time_ms):
        return bytes_moved / 1e9 / (time_ms / 1000)

    return to_gbps(median_ms), to_gbps(max_ms), to_gbps(min_ms)


if __name__ == "__main__":
    test_online_softmax((1823, 781))
    test_online_softmax((4, 3))
    test_online_softmax((64, 100_000))  # longer than the fused kernel allows
    test_online_softmax((2, 1_000_000))
    test_online_softmax((1823, 781), dtype=torch.float16, atol=1e-3, rtol=1e-3)
    test_online_softmax_rescale()
    test_online_softmax_large_values()
    test_online_softmax_strided()
    benchmark.run(print_data=True, show_plots=True)
