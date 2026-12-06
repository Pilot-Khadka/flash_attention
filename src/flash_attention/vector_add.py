import torch
import triton
import triton.language as tl

torch.manual_seed(0)
DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # the last block runs past n_elements when it isn't a multiple of BLOCK_SIZE;
    # masked lanes are neither read nor written
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)

    output = x + y

    tl.store(pointer=output_ptr + offsets, value=output, mask=mask)


def add(
    x: torch.Tensor,
    y: torch.Tensor,
    block_size: int = 1024,
):
    # kernels can't allocate memory, so the output is allocated up front
    output = torch.empty_like(x)
    assert x.device == DEVICE and y.device == DEVICE and output.device == DEVICE

    n_elements = output.numel()

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=block_size)
    return output


def test_add_kernel(
    size: tuple,
    atol: float = 1e-3,
    rtol: float = 1e-3,
    device=DEVICE,
):
    if isinstance(size, int):
        size = (size,)

    x = torch.randn(size=size, device=device)
    y = torch.randn(size=size, device=device)

    z_tri = add(x, y)
    z_pytorch = x + y

    torch.testing.assert_close(z_tri, z_pytorch, atol=atol, rtol=rtol)
    print("Numerical test passed")


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=[2**i for i in range(12, 28, 1)],
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "torch"],
        line_names=["Triton", "Torch"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="vector-add-performance",
        args={},
    )
)
def benchmark(size, provider):
    quantiles = [0.5, 0.2, 0.8]
    x = torch.rand(size, device=DEVICE)
    y = torch.rand(size, device=DEVICE)

    if provider == "torch":
        median_ms, min_ms, max_ms = triton.testing.do_bench(
            fn=lambda: x + y,
            quantiles=quantiles,
        )
    if provider == "triton":
        median_ms, min_ms, max_ms = triton.testing.do_bench(
            fn=lambda: add(x, y),
            quantiles=quantiles,
        )

    # x and y are read, output is written
    bytes_moved = 3 * x.numel() * x.element_size()

    def to_gbps(time_ms):
        seconds = time_ms / 1000
        gigabytes = bytes_moved / 1e9
        return gigabytes / seconds

    return (
        to_gbps(median_ms),
        to_gbps(max_ms),
        to_gbps(min_ms),
    )


if __name__ == "__main__":
    test_add_kernel(size=(1024, 1024))
    test_add_kernel(size=(1023, 1023))
    test_add_kernel(size=(1025, 1025))
    benchmark.run(print_data=True, show_plots=True)
