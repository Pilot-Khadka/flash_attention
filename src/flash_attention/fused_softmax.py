import torch
import triton
import triton.language as tl

torch.manual_seed(0)
DEVICE = triton.runtime.driver.active.get_active_torch_device()


def softmax_naive(x: torch.Tensor):
    """Row-wise softmax in plain PyTorch, used as a reference.

    softmax(x)_j = exp(x_j - max(x)) / sum_k exp(x_k - max(x))
    Subtracting the row max doesn't change the result (it cancels in the ratio)
    but keeps exp() from overflowing: every exponent is <= 0, so exp() <= 1.

    Each line below is a separate kernel launch that reads/writes DRAM:
      read MN + write M        (max)
      read MN + M, write MN    (subtract)
      read MN, write MN        (exp)
      read MN, write M         (sum)
      read MN + M, write MN    (divide)
    ~5MN reads + 3MN writes, versus 1MN read + 1MN write for a fused kernel.
    """
    x_max = x.max(dim=1)[0]
    z = x - x_max[:, None]
    numerator = torch.exp(z)
    denominator = numerator.sum(dim=1)
    return numerator / denominator[:, None]


@triton.jit
def softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(axis=0)

    # use the row stride, not n_cols: they differ for a slice like x[:, :100]
    row_start_ptr = input_ptr + row_idx * input_row_stride

    # BLOCK_SIZE is the next power of 2 >= n_cols (tl.arange needs a power of 2),
    # so mask off the tail of the block that's past the end of the row
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # -inf padding doesn't change the max, and exp(-inf) = 0 adds nothing to the sum
    row = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float("inf"))

    # accumulate in fp32 even for fp16 inputs: exp/sum lose precision in fp16
    row = row.to(tl.float32)

    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator

    # tl.store casts the fp32 result back to the output dtype
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    tl.store(output_row_start_ptr + col_offsets, softmax_output, mask=mask)


def softmax(x: torch.Tensor):
    assert x.ndim == 2, "expected a 2D tensor (M, N)"
    assert x.device == DEVICE
    n_rows, n_cols = x.shape

    # the whole row has to fit on-chip at once. Past ~64K columns this spills out
    # of registers and gets slow (or fails to compile). Removing this limit is
    # exactly what online softmax / flash attention does: process the row in blocks.
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    assert BLOCK_SIZE <= 65536, f"row too long for single-block softmax: {n_cols}"

    # more warps (threads) per program for longer rows, so each thread holds
    # fewer elements in its registers
    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16

    y = torch.empty_like(x)

    grid = (n_rows,)
    softmax_kernel[grid](
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return y


def test_softmax(
    size: tuple,
    dtype=torch.float32,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    device=DEVICE,
):
    x = torch.randn(size=size, device=device, dtype=dtype)

    y_triton = softmax(x)
    y_naive = softmax_naive(x)
    y_torch = torch.softmax(x, dim=1)

    torch.testing.assert_close(y_triton, y_torch, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_naive, y_torch, atol=atol, rtol=rtol)
    print(f"Numerical test passed {tuple(size)} {dtype}")


def test_softmax_large_values():
    # without subtracting the max, exp(1000) = inf and the result is nan
    x = torch.tensor([[1000.0, 1001.0, 1002.0]], device=DEVICE)
    y = softmax(x)
    assert not torch.isnan(y).any()
    torch.testing.assert_close(y, torch.softmax(x, dim=1))
    print("Large-value test passed")


def test_softmax_strided():
    # a column slice is non-contiguous: row stride (1024) != n_cols (500)
    x = torch.randn(256, 1024, device=DEVICE)[:, :500]
    torch.testing.assert_close(softmax(x), torch.softmax(x, dim=1))
    print("Strided test passed")


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["N"],
        x_vals=[128 * i for i in range(2, 64, 2)],
        line_arg="provider",
        line_vals=["triton", "torch", "naive"],
        line_names=["Triton", "Torch", "Naive"],
        styles=[("blue", "-"), ("green", "-"), ("red", "--")],
        ylabel="GB/s",
        plot_name="softmax-performance",
        args={"M": 4096},
    )
)
def benchmark(M, N, provider):
    quantiles = [0.5, 0.2, 0.8]
    x = torch.randn(M, N, device=DEVICE, dtype=torch.float32)

    if provider == "triton":
        fn = lambda: softmax(x)  # noqa: E731
    if provider == "torch":
        fn = lambda: torch.softmax(x, dim=1)  # noqa: E731
    if provider == "naive":
        fn = lambda: softmax_naive(x)  # noqa: E731

    median_ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=quantiles)

    # count the minimum traffic (read x once, write y once) for every provider,
    # so this is "effective" bandwidth: naive moves ~4x more bytes than it's
    # credited for, which is why it scores lower
    bytes_moved = 2 * x.numel() * x.element_size()

    def to_gbps(time_ms):
        return bytes_moved / 1e9 / (time_ms / 1000)

    return to_gbps(median_ms), to_gbps(max_ms), to_gbps(min_ms)


if __name__ == "__main__":
    test_softmax((1823, 781))
    test_softmax((1024, 1024))
    test_softmax((4, 3))
    test_softmax((128, 20000))
    test_softmax((1823, 781), dtype=torch.float16, atol=1e-3, rtol=1e-3)
    test_softmax_large_values()
    test_softmax_strided()
    benchmark.run(print_data=True, show_plots=True)
