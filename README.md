# flash_attention

FlashAttention (forward and backward) built from scratch in [Triton](https://triton-lang.org).

## files

| # | file | idea |
|---|---|---|
| 1 | [`vector_add.py`](src/flash_attention/vector_add.py) | triton basics: programs, blocks, masks, loading from DRAM into on-chip memory |
| 2 | [`matmul.py`](src/flash_attention/matmul.py) | tiling: each program calculates one output tile with `tl.dot`, looping over K |
| 3 | [`fused_softmax.py`](src/flash_attention/fused_softmax.py) | fusion: read a row once, do max/exp/sum/divide on-chip, write once |
| 4 | [`online_softmax.py`](src/flash_attention/online_softmax.py) | softmax over rows of any length, in blocks, with a running max and sum |
| 5 | [`attention.py`](src/flash_attention/attention.py) | flash attention forward: tiled `QK^T` + online softmax applied to the output |
| 6 | [`attention_backward.py`](src/flash_attention/attention_backward.py) | flash attention backward: recalculate `P` from the saved log-sum-exp, plus the autograd wrapper |

## main idea

**why flash attention?** Standard attention builds full `N x N` matrix `S = QK^T`, writes it to GPU memory, reads it back for the softmax, then writes and reads `P` again. Memory grows as `N^2`, and the GPU spends most of its time moving data instead of in calculation.

**online softmax** ([`online_softmax.py`](src/flash_attention/online_softmax.py)) Naive softmax needs the row max and the row sum, but they can be built up one block at a time. When a new block has a bigger max, rescale what you have so far:

```
m_new = max(m, max(block))
l     = l * exp(m - m_new) + sum(exp(block - m_new))
```

**flash attention forward** ([`attention.py`](src/flash_attention/attention.py)) applies the same rescaling to the output itself. Each program keeps one block of `Q` on-chip and streams over blocks of `K` and `V`:

```
S_tile = Q_block @ K_tile^T * scale
m_new  = max(m, rowmax(S_tile))
P_tile = exp(S_tile - m_new)
l      = l * exp(m - m_new) + rowsum(P_tile)
acc    = acc * exp(m - m_new) + P_tile @ V_tile
...
O = acc / l
```

`S` and `P` only ever exist as small tiles on-chip, so memory traffic and memory use grow linearly in `N`. The kernel also saves `L = m + log(l)` per row for the backward pass.

**flash attention backward** ([`attention_backward.py`](src/flash_attention/attention_backward.py)) needs `P` again. Instead of storing it, it recalculates it block by block as `P = exp(S - L)`. It uses three simple kernels:

1. `D = rowsum(dO * O)`
2. `dK, dV`: each program owns a block of keys and loops over all query blocks
3. `dQ`: each program owns a block of queries and loops over all key blocks

Kernels 2 and 3 both recalculate `P`, which costs some speed. In return, every program writes only its own output block, so no atomics or synchronization are needed.

## usage

```python
import torch
from flash_attention.attention_backward import flash_attention

q = torch.randn(4, 8, 4096, 64, device="cuda", dtype=torch.float16, requires_grad=True)
k = torch.randn_like(q, requires_grad=True)
v = torch.randn_like(q, requires_grad=True)

o = flash_attention(q, k, v, causal=True)  # (batch, heads, seq_len, head_dim)
o.sum().backward()                         # gradients through our Triton kernels
```

Supported: fp16 and bf16 (bf16 needs Ampere or newer), causal and full attention, any sequence length, and head dims 16, 32, 64 and 128. Forward-only: `flash_attention.attention.attention`.

## running

Requires an NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python src/flash_attention/attention.py           # tests + forward benchmark
uv run python src/flash_attention/attention_backward.py  # tests + backward benchmark
```

Each file runs its own correctness tests against PyTorch, then a benchmark that prints a table and saves a plot.

## results

Measured on an **NVIDIA RTX PRO 6000 Blackwell** (sm_120, 96 GB, ~1.8 TB/s), with PyTorch 2.11 and Triton 3.6. Attention benchmarks use batch 4, 8 heads, head dim 64, fp16.

**attention forward** (TFLOPS):

| Tokens | Ours | PyTorch SDPA | Naive | Ours, causal | SDPA, causal |
|---|---|---|---|---|---|
| 512 | **97** | 83 | 23 | **52** | 45 |
| 2K | 267 | 274 | 13 | **182** | 158 |
| 8K | 342 | 352 | 13 | 270 | 300 |
| 16K | 342 | 352 | out of memory | 293 | 329 |

**attention backward** (TFLOPS):

| Tokens | Ours | PyTorch SDPA | Naive | Ours, causal | SDPA, causal |
|---|---|---|---|---|---|
| 512 | **85** | 83 | 30 | **44** | 42 |
| 1K | 143 | 143 | 21 | 90 | 91 |
| 4K | 225 | 293 | 20 | 179 | 240 |
| 16K | 229 | 334 | out of memory | 216 | 314 |

Naive attention runs out of memory at 16K tokens even on 96 GB, because the score matrix alone takes over 30 GB.

**warm-up kernels:**

- **vector add:** ~1.47 TB/s, the same as PyTorch.
- **fused softmax:** ~1.44 TB/s, at or above `torch.softmax` at every row length, and about 3.5x faster than the unfused PyTorch version.
- **online softmax:** handles rows of 1M+ columns, which the fused kernel can't. It reads each row twice, so it runs at about 2/3 of fused speed.
- **matmul:** a deliberately simple version with fixed 16x16 tiles. It gets 43 TFLOPS versus 374 for cuBLAS, because tiles that small can't keep tensor cores busy.

### where the runs are slow

- **long causal sequences in the forward pass** (~90% of SDPA): every `K/V` block applies the causal mask, but only blocks on the diagonal need it.
- **backward pass** (~70% of SDPA on long sequences): `P` and `dP` are recalculated in two separate kernels, 7 matmuls instead of 5, and the block sizes are fixed rather than tuned.

## references

- Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) (2022)
- Dao, [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) (2023)
- Milakov & Gimelshein, [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) (2018)
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html)
