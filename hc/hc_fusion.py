"""B1 HC down projection with the model's scaled SiLU output stage."""

import os

import torch
import triton
import triton.language as tl

_seen = set()

@triton.jit
def _down_silu_kernel(X, W, Y, N: tl.constexpr, K: tl.constexpr, LORA: tl.constexpr,
                      HC: tl.constexpr, R: tl.constexpr, BK: tl.constexpr):
    # Match the installed hc_gemv_next._row_gemv reduction and store conversion.
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, BK)
    x = tl.load(X + cols, cols < K, 0).to(tl.float32)
    w = tl.load(W + rows[:, None] * K + cols[None, :],
                (rows[:, None] < N) & (cols[None, :] < K), 0).to(tl.float32)
    values = tl.sum(w * x[None, :], axis=1)
    rounded = values.to(tl.float16).to(tl.float32)
    scaled = rounded / HC
    activated = scaled * tl.sigmoid(scaled)
    tl.store(Y + rows, tl.where(rows < LORA, activated, rounded), rows < N)


@torch.library.custom_op("g292_hc::down_silu", mutates_args=())
def down_silu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    n, k = weight.shape
    if x.shape != (1, 10240) or k != 10240 or n not in (320, 336):
        raise ValueError("unsupported HC B1 down projection")
    output = x.new_empty((1, n))
    _down_silu_kernel[(n,)](x, weight, output, n, k, 320, 4, 1, 16384, num_warps=8)
    return output


@down_silu.register_fake
def _fake(x, weight):
    return x.new_empty((1, weight.shape[0]))


def enabled_for(hc):
    if os.environ.get("G292_HC_FUSION") != "1":
        return False
    from vllm.models.qwen4_exp.nvidia.hc_gemv_next import _dispatch
    layer = hc.input_mix_weight_down_block_inject if hc.use_combine else hc.input_mix_weight_down
    return (hc.lora_rank == 320 and hc.hc_count == 4
            and hc.pad_size == (12 if hc.use_combine else 0)
            and layer.bias is None and getattr(layer.quant_method, "_gemm_impl", None) is _dispatch
            and hc.input_mix_weight_up.bias is None
            and getattr(hc.input_mix_weight_up.quant_method, "_gemm_impl", None) is _dispatch)


def try_fused_down(hc, x):
    if not hc._g292_fuse_down or x.shape != (1, 10240):
        return None
    layer = hc.input_mix_weight_down_block_inject if hc.use_combine else hc.input_mix_weight_down
    weight = layer.weight
    n = 336 if hc.use_combine else 320
    if (not x.is_cuda or x.device != weight.device or x.dtype != torch.float16
            or weight.dtype != x.dtype or weight.shape != (n, 10240)
            or not x.is_contiguous() or not weight.is_contiguous()
            or torch.cuda.get_device_capability(x.device) != (7, 5)):
        return None
    out = down_silu(x, weight)
    if n not in _seen:
        _seen.add(n)
        print(f"G292_HC_FUSED_DOWN_ACTIVE N={n} K=10240 M=1", flush=True)
    return out[:, :320], out[:, 320:324] if hc.use_combine else None
