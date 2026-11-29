"""Create a separate overlay for the measured G292 SM75 hyperconnection module."""

import argparse
import hashlib
from pathlib import Path
import textwrap


HASHES = {"hyperconnection.py": "42b7a7afa2d3120966feda3fe171a45d8412b907fcd2d2807ab00ebfdecf0aca",
          "hc_gemv_next.py": "b3cbec178f8fddd19c59d700b109387a7e5fd1ce10cd884de4822237d0fb2f93",
          "ops/hc.py": "f4af1d4bf4564c6ce18b59f5aa3bc6e4c07a8e785a671de26ff4a92f62927813"}


def build(source):
    for name, sha in HASHES.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"unsupported HC source {name}")
    source_text = (source / "hyperconnection.py").read_text()
    install = "        install_hc_candidate(self)\n"
    start = source_text.index("        if self.use_combine:", source_text.index("    def mix("))
    end_marker = "        lora = hc_silu(lora, self.hc_count)\n"
    end = source_text.index(end_marker, start) + len(end_marker)
    baseline = source_text[start:end]
    if source_text.count(baseline) != 2 or source_text.count(install) != 1:
        raise ValueError("unexpected HC module entry points")
    source_text = source_text.replace(
        "from .ops.hc import (",
        "from .hc_fusion import enabled_for, try_fused_down\nfrom .hc_up_fusion import try_fused_up\nfrom .ops.hc import (",
    ).replace(install, install + "        self._g292_fuse_down = enabled_for(self)\n")
    source_text = source_text.replace(baseline,
        "        fused = try_fused_down(self, xn)\n"
        "        if fused is None:\n" + textwrap.indent(baseline, "    ") +
        "        else:\n            lora, injection = fused\n")
    up = ("        gate = self.input_mix_weight_up(lora)  # [M, D]\n"
          "        block_input = hc_gate_mix(xn, gate, self.hc_count)\n")
    if source_text.count(up) != 2:
        raise ValueError("unexpected HC gate mix entry points")
    source_text = source_text.replace(up,
        "        block_input = try_fused_up(self, lora, xn) if fused is not None else None\n"
        "        if block_input is None:\n" + textwrap.indent(up, "    "))
    compile(source_text, "hyperconnection.py", "exec")
    return source_text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="installed qwen4_exp/nvidia directory")
    parser.add_argument("--output", type=Path, required=True, help="new hyperconnection.py path")
    args = parser.parse_args()
    result = build(args.source)
    with args.output.open("x") as output:
        output.write(result)
