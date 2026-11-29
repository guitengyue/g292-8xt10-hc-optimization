"""SM75 B1 HC up projection with four-stream gate mixing."""
import torch
import triton
import triton.language as tl

_logged = False

@triton.jit
def _up_mix(X, W, NORM, OUT, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, 512)
    x = tl.load(X + cols, cols < 320, 0).to(tl.float32)
    result = tl.full((ROWS,), 0, tl.float32)
    for stream in tl.static_range(4):
        index = stream * 2560 + rows
        weight = tl.load(W + index[:, None] * 320 + cols[None, :],
                         cols[None, :] < 320, 0).to(tl.float32)
        gate = tl.sum(weight * x[None, :], axis=1).to(tl.float16).to(tl.float32)
        norm = tl.load(NORM + index).to(tl.float32)
        result += tl.sigmoid(gate) * norm
    tl.store(OUT + rows, result / 4)


def run_up(x, weight, norm, rows, warps):
    output = norm.new_empty((1, 2560))
    _up_mix[(2560 // rows,)](x, weight, norm, output, rows, num_warps=warps)
    return output


@torch.library.custom_op("g292_hc::up_mix", mutates_args=())
def up_mix(x: torch.Tensor, weight: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
    return run_up(x, weight, norm, 4, 4)


@up_mix.register_fake
def _fake(x, weight, norm):
    return norm.new_empty((1, 2560))


def try_fused_up(hc, lora, norm):
    global _logged
    weight = hc.input_mix_weight_up.weight
    if (not lora.is_cuda or lora.device != weight.device or lora.device != norm.device
            or lora.dtype != torch.float16 or norm.dtype != lora.dtype or weight.dtype != lora.dtype
            or weight.shape != (10240, 320) or lora.shape != (1, 320) or norm.shape != (1, 10240)
            or not lora.is_contiguous() or not weight.is_contiguous() or not norm.is_contiguous()):
        return None
    out = up_mix(lora, weight, norm)
    if not _logged:
        _logged = True
        print("G292_HC_FUSED_UP_ACTIVE N=10240 K=320 M=1 rows=4 warps=4", flush=True)
    return out
