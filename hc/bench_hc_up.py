"""Measure gate-mix fusion using rotating real Swift layer weights on a T10."""
import argparse
import json
from pathlib import Path
import statistics

import torch
from safetensors import safe_open
from vllm.models.qwen4_exp.nvidia.hc_gemv_next import hc_gemv
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix
from hc_up_fusion import run_up


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Swift checkpoint directory")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists() or torch.cuda.get_device_capability() != (7, 5):
        parser.error("need a new output file and SM75")
    torch.manual_seed(20261128)
    index = json.loads((a.model / "model.safetensors.index.json").read_bytes())["weight_map"]
    mats = []
    for layer in range(0, 24, 3):
        key = f"model.language_model.layers.{layer}.attn_hyper_connection.input_mix_weight_up.weight"
        with safe_open(a.model / index[key], framework="pt", device="cpu") as f:
            mats.append(f.get_tensor(key).to(device="cuda", dtype=torch.float16))
    def reference(x, w, v):
        return hc_gate_mix(v, hc_gemv(x, w), 4)
    result = []
    for rows, warps in ((4, 4), (8, 8), (8, 4), (16, 8), (32, 8), (16, 4), (4, 2)):
        def fused(x, w, v):
            return run_up(x, w, v, rows, warps)
        compared = differences = 0
        for scale in (0.0, .01, 1.0, 4.0):
            for w in mats:
                x = torch.randn((1, 320), device="cuda", dtype=torch.float16) * scale
                v = torch.randn((1, 10240), device="cuda", dtype=torch.float16)
                old, new = reference(x, w, v), fused(x, w, v)
                differences += (old.view(torch.int16) != new.view(torch.int16)).sum().item()
                compared += old.numel()
        row = {"rows": rows, "warps": warps, "compared": compared, "bit_mismatches": differences}
        if not differences:
            graphs = []
            for fn in (reference, fused):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    outputs = [fn(x, w, v) for w in mats]
                graphs.append((g, outputs))
            for g, _ in graphs:
                for _ in range(8):
                    g.replay()
            samples = [[], []]
            for i in range(7):
                for j in ((0, 1) if i % 2 == 0 else (1, 0)):
                    g = graphs[j][0]
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    for _ in range(50):
                        g.replay()
                    end.record()
                    end.synchronize()
                    samples[j].append(start.elapsed_time(end) * 1000 / (50 * len(mats)))
            row.update(original_us=statistics.median(samples[0]), fused_us=statistics.median(samples[1]),
                       samples_us=samples)
        result.append(row)
        print({k: v for k, v in row.items() if k != "samples_us"}, flush=True)
    with a.output.open("x") as f:
        json.dump({"gpu": torch.cuda.get_device_name(), "variants": result}, f, indent=2)
        print(file=f)


if __name__ == "__main__":
    main()
