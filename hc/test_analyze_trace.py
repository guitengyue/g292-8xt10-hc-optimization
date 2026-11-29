import gzip
import json
from pathlib import Path
import tempfile
import unittest

from analyze_trace import Activity, analyze, events, family, timeline


def x(name, cat, t, dur, **args):
    return dict(ph="X", name=name, cat=cat, ts=t, dur=dur, tid=1, pid=1, args=args)


class TraceTests(unittest.TestCase):
    def test_fused_kernel_names(self):
        for name in ("_down_silu_kernel", "_up_mix"):
            self.assertEqual(family(name, {}), "hc_projection")

    def test_overlap(self):
        rows = [Activity(0, 8, "a", "collective", None, "0", 1),
                Activity(2, 6, "b", "moe", None, "0", 2),
                Activity(14, 19, "c", "moe", None, "0", 2)]
        result = timeline(rows, 0, 20, 2)
        self.assertEqual(result["busy_union_us"], 13)
        self.assertEqual(result["collective_only_us"], 4)
        self.assertEqual(result["collective_with_other_us"], 4)
        self.assertEqual(result["idle_gaps_us"]["max"], 6)
        self.assertEqual(result["idle_us"], 7)

    def test_replays_and_worker_boundaries(self):
        raw = []
        for i in range(6):
            start = 100 * i
            raw.append(x("execute_context_0(0)_generation_1(1)", "user_annotation", start, 17))
            raw.append(x("cudaGraphLaunch", "cuda_runtime", start + 1, 2, correlation=i+1))
            for j,name in enumerate(["gemm", "nccl", "norm", "sample"]):
                raw.append(x(name, "kernel", start + 10 + j * 3, 4,
                             correlation=i+1, stream=j % 2, device=0))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rank3.trace.json.gz"
            with gzip.open(p, "wt") as f:
                json.dump({"traceEvents":raw}, f)
            result = analyze(p,3,"c1",None)
            self.assertEqual(result["period_us_all"]["n"],5)
            self.assertEqual(result["period_us_all"]["p95"],100)
            self.assertEqual(result["replay_boundaries"]["matched_generation_tokens"],1)
            self.assertEqual(result["outlying_period_indices"],[])
            self.assertEqual(result["full_observed_gpu_trace"]["collective_only_us"],12)

    def test_no_invented_token_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"rank0.json"
            p.write_text(json.dumps({"traceEvents":[x("nccl","kernel",0,7,stream=7,device=0)]}))
            result = analyze(p,0,"c1",None)
            self.assertEqual(result["replay_boundaries"]["method"],"unresolved")
            self.assertIsNone(result["period_us_all"]["p50"])
            p.write_text('{"traceEvents":[{"ph":')
            with self.assertRaisesRegex(ValueError,"truncated"):
                list(events(p))


if __name__ == "__main__":
    unittest.main()
