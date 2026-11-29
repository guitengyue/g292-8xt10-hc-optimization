"""Check HC bit identity, then time original and fused CUDA graphs on one SM75."""

import argparse
import json
from pathlib import Path
import statistics

import torch
from safetensors import safe_open
from vllm.models.qwen4_exp.nvidia.hc_gemv_next import hc_gemv
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu

from hc_fusion import down_silu


def weights(model, count, n):
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    def tensor(key):
        with safe_open(model / index[key], framework="pt", device="cpu") as file:
            return file.get_tensor(key).to(device="cuda", dtype=torch.float16)
    matrices = []
    for i in range(count):
        prefix = f"model.language_model.layers.{i * 3}.attn_hyper_connection."
        down = tensor(prefix + "input_mix_weight_down.weight")
        if n == 336:
            inject = tensor(prefix + "block_inject_weight.weight")
            padding = down.new_zeros((12, down.shape[1]))
            down = torch.cat((down, inject, padding), dim=0)
        matrices.append(down)
    return matrices


def reference(x, w):
    raw = hc_gemv(x, w)
    return hc_silu(raw[:, :320], 4), raw[:, 320:]


def candidate(x, w):
    result = down_silu(x, w)
    return result[:, :320], result[:, 320:]


def make_graph(fn, matrices, x):
    # Rotate distinct layers so the weight set exceeds the SM75 L2 cache.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [fn(x, w) for w in matrices]
    return graph, outputs


def time_graph(graph, matrix_count, repeats):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (repeats * matrix_count)


def bench(model, n):
    matrices = weights(model, 8, n)
    mismatches = compared = 0
    for scale in (0., 0.003, 1., 4.):
        for w in matrices:
            x = torch.randn(1, 10240, device="cuda", dtype=torch.float16) * scale
            for a, b in zip(reference(x, w), candidate(x, w)):
                mismatches += torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item()
                compared += a.numel()
    if mismatches:
        return {"N": n, "K": 10240, "bit_mismatches": mismatches, "compared_fp16": compared}
    a, keep_a = make_graph(reference, matrices, x)
    b, keep_b = make_graph(candidate, matrices, x)
    for _ in range(10):
        a.replay()
        b.replay()
    rows = []
    for index in range(9):
        modes = [("original", a), ("fused", b)]
        if index % 2:
            modes.reverse()
        rows.append({name: time_graph(graph, len(matrices), 60) for name, graph in modes})
    med_a, med_b = [statistics.median(row[k] for row in rows) for k in ("original", "fused")]
    return {"N": n, "K": 10240, "rotated_layers": len(keep_a), "compared_fp16": compared,
            "bit_mismatches": 0, "microseconds_per_projection": rows,
            "original_us": med_a, "fused_us": med_b, "relative_time": med_b / med_a}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Swift checkpoint directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or torch.cuda.get_device_capability() != (7, 5):
        parser.error("require a new result and SM75")
    torch.manual_seed(20261128)
    with torch.inference_mode():
        shapes = [bench(args.model, n) for n in (320, 336)]
    with args.output.open("x") as out:
        json.dump({"gpu": torch.cuda.get_device_name(), "shapes": shapes}, out, indent=2)
        print(file=out)
    print(shapes, flush=True)
    if any(shape["bit_mismatches"] for shape in shapes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
