"""Summarize one set of per-rank Kineto Chrome traces without adding GPU busy times."""

import argparse
from collections import Counter, defaultdict, namedtuple
import gzip
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


Activity = namedtuple("Activity", "start end name kind correlation device stream")
GROUP_NAMES = [
    ("collective", r"nccl|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|pcie.?ipc|cross_device_reduce"),
    ("hc_projection", r"^(?:_row_gemv|_down_silu_kernel|_up_mix)$|^_hc_"),
    ("moe", r"moe|expert"),
    ("attention", r"qsa|attention|flashinfer.*(decode|prefill)|paged.*(attention|kv)|mamba|delta.?rule|causal_conv|gdn"),
    ("dense_gemm", r"gemm|gemv|cutlass|cublas|matmul|marlin|gptq"),
    ("ple", r"ple_embedding|tiered_ple|ngram"),
    ("routing_sampling", r"sampling|softmax|argmax|topk|top_k|top_p|random|multinomial"),
    ("norm_elementwise", r"norm|elementwise|vectorized|silu|gelu|rotary|rope|mem_copy"),
]
FAMILIES = [(group, re.compile(pattern, re.I)) for group, pattern in GROUP_NAMES]
GRAPH_LAUNCH = re.compile(r"^(?:cu|cuda)GraphLaunch(?:$|[_ (])")
EXECUTE = re.compile(r"^execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")


def events(path):
    """Decode individual array items, avoiding a second in-memory copy of the full trace."""
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        buf = ""
        chunk = 256 * 1024
        while True:
            segment = f.read(chunk)
            if not segment:
                raise ValueError(f"{path}: traceEvents array not found")
            buf += segment
            start = re.search(r'"traceEvents"\s*:\s*\[', buf)
            if start:
                position = start.end()
                break
            if len(buf) > 8 * 1024 * 1024:
                raise ValueError(f"{path}: trace header too large")
        decoder = json.JSONDecoder()
        while True:
            while position < len(buf) and buf[position] in " \r\n\t,":
                position += 1
            if position < len(buf) and buf[position] == "]":
                return
            try:
                item, end = decoder.raw_decode(buf, position)
            except json.JSONDecodeError:
                more = f.read(chunk)
                if not more or len(buf) - position > 64 * 1024 * 1024:
                    raise ValueError(f"{path}: truncated or malformed event")
                buf = buf[position:] + more
                position = 0
                continue
            if not isinstance(item, dict):
                raise ValueError(f"{path}: non-object trace event")
            yield item
            position = end


def family(name, cache):
    if name not in cache:
        cache[name] = next((g for g, pat in FAMILIES if pat.search(name)), "other_kernel")
    return cache[name]


def percentile(data, q):
    values = sorted(data)
    if not values:
        return None
    x = (len(values) - 1) * q
    lo = int(x)
    return values[lo] + (x - lo) * (values[math.ceil(x)] - values[lo])


def stats(data):
    values = list(data)
    return {"n": len(values), "min": min(values, default=None), "p50": percentile(values, 0.5),
            "p95": percentile(values, 0.95), "max": max(values, default=None)}


def gap_neighbors(rows, limit=10):
    """All-stream idle intervals with the last-finishing and next-starting GPU activity."""
    preceding = rows[0]
    gaps = []
    for next_op in rows[1:]:
        if next_op.start > preceding.end:
            gaps.append((next_op.start-preceding.end, preceding, next_op))
        if next_op.end > preceding.end:
            preceding = next_op
    selected = sorted(gaps, key=lambda item: -item[0])[:limit]
    return [{"duration_us": gap, "offset_from_first_activity_us": a.end-rows[0].start,
             "preceding_kernel": a.name, "following_kernel": b.name,
             "preceding_stream": a.stream, "following_stream": b.stream} for gap,a,b in selected]


def timeline(activities, begin, end, top_count):
    points = []
    names = Counter()
    counts = Counter()
    sums = Counter()
    for a in activities:
        lo, hi = max(a.start, begin), min(a.end, end)
        if hi <= lo:
            continue
        points.extend(((lo, 1, a.kind), (hi, -1, a.kind)))
        names[a.name] += hi - lo
        counts[a.name] += 1
        sums[a.kind] += hi - lo
    points.sort()
    active = Counter()
    unions = Counter()
    busy = collective_only = comm_plus_other = overlap = 0.0
    last = begin
    gaps = []
    for t, delta, group in points:
        span = t - last
        if span:
            if active:
                busy += span
                if sum(active.values()) > 1:
                    overlap += span
                for g in active:
                    unions[g] += span
                if "collective" in active:
                    if len(active) == 1:
                        collective_only += span
                    else:
                        comm_plus_other += span
            else:
                gaps.append(span)
        active[group] += delta
        if not active[group]:
            del active[group]
        last = t
    if end > last:
        gaps.append(end - last)
    duration = end - begin
    result = {"duration_us": duration, "activities": sum(counts.values()), "busy_union_us": busy,
              "idle_us": max(0., duration - busy), "activity_overlap_union_us": overlap,
              "collective_only_us": collective_only, "collective_with_other_us": comm_plus_other,
              "idle_gaps_us": stats(gaps), "group_union_us": dict(unions), "group_sum_us": dict(sums)}
    if top_count:
        result["top_names_by_device_time"] = [{"name": n, "sum_us": d, "calls": counts[n]}
                                              for n, d in names.most_common(top_count)]
    return result


def collect(path):
    devices = defaultdict(list)
    launches = {}
    runtime = {}
    labels = Counter()
    annotations = []
    graph_metadata = Counter()
    families = {}
    for ev in events(path):
        if ev.get("ph") != "X":
            continue
        cat, name, args = ev.get("cat", ""), ev.get("name", ""), ev.get("args") or {}
        t, d = ev.get("ts"), ev.get("dur")
        if not isinstance(t, (float, int)) or not isinstance(d, (float, int)) or d <= 0:
            continue
        if cat == "kernel" or cat in ("gpu_memcpy", "gpu_memset"):
            name = sys.intern(name)
            device = str(args.get("device", ev.get("pid")))
            kind = family(name, families) if cat == "kernel" else cat
            correlation = args.get("correlation")
            devices[device].append(Activity(t, t+d, name, kind, correlation, device, args.get("stream")))
            for k in args:
                if "graph" in k.lower() and args[k]:
                    graph_metadata[k] += 1
        elif cat in ("cuda_runtime", "cuda_driver") or GRAPH_LAUNCH.search(name):
            correlation = args.get("correlation")
            if correlation is not None:
                record = (t, t+d, ev.get("tid"))
                runtime[correlation] = record
                if GRAPH_LAUNCH.search(name):
                    launches[correlation] = record
        elif cat in ("user_annotation", "gpu_user_annotation", "python_function") and re.search(
            r"ProfilerStep|decode|prefill|execute_context|execute_model|forward_context", name, re.I
        ):
            labels[name] += 1
            if cat != "python_function":
                annotations.append((name, t, t+d, ev.get("tid"), cat))
    if len(devices) != 1:
        raise ValueError(f"{path}: expected a single GPU in this rank file; counts "
                         f"{ {k: len(v) for k,v in devices.items()} }")
    device, rows = next(iter(devices.items()))
    rows.sort(key=lambda a: a.start)
    return device, rows, launches, runtime, labels, annotations, graph_metadata


def worker_regions(rows, runtime, annotations):
    """Attribute launches on the worker thread to its vLLM scheduler annotation."""
    hosts = [(name,t,end,tid) for name,t,end,tid,cat in annotations
             if EXECUTE.match(name) and cat == "user_annotation"]
    hosts.sort(key=lambda h: h[1])
    by_corr = {}
    for corr,(queued,_,tid) in runtime.items():
        owner = next((i for i,(_,start,end,thread) in enumerate(hosts) if thread==tid and start<=queued<end), None)
        if owner is not None:
            by_corr[corr] = owner
    linked = defaultdict(list)
    for a in rows:
        if a.correlation in by_corr:
            linked[by_corr[a.correlation]].append(a)
    result = []
    for i,(name,t,end,_) in enumerate(hosts):
        prefills,context_tokens,requests,tokens = map(int, EXECUTE.match(name).groups())
        group = linked[i]
        kernels = [a for a in group if a.kind not in ("gpu_memcpy","gpu_memset")]
        item = {"annotation":name,"cpu_index":i,"cpu_scope_us":end-t,
                "context_requests":prefills,"context_tokens":context_tokens,
                "generation_requests":requests,"generation_tokens":tokens,
                "correlated_gpu_kernel_count":len(kernels)}
        if kernels:
            item["first_gpu_kernel_us"] = min(a.start for a in kernels)
            item["last_gpu_kernel_end_us"] = max(a.end for a in kernels)
            if context_tokens:
                item["linked_gpu_activity"] = timeline(group, min(a.start for a in group),
                                                       max(a.end for a in group), 12)
        result.append(item)
    return result


def gpu_marked_regions(annotations, rows):
    busy = Counter()
    for row in rows:
        if row.kind not in ("gpu_memcpy", "gpu_memset"):
            busy[str(row.stream)] += row.end-row.start
    if not busy:
        return []
    primary = busy.most_common(1)[0][0]
    selected = sorted((t,end,name) for name,t,end,tid,cat in annotations
                      if cat == "gpu_user_annotation" and str(tid) == primary and EXECUTE.match(name))
    result = []
    for begin,end,name in selected:
        n_ctx,t_ctx,n_gen,t_gen = map(int, EXECUTE.match(name).groups())
        item = {"annotation":name, "first_activity_us":begin, "end_us":end,
                "stream":primary, "context_requests":n_ctx, "context_tokens":t_ctx,
                "generation_requests":n_gen, "generation_tokens":t_gen}
        if t_ctx:
            item["all_streams_in_marked_span"] = timeline(rows, begin, end, 12)
        result.append(item)
    return result


def steps(rows, launches, annotations, anchor):
    groups = defaultdict(list)
    for a in rows:
        if a.correlation in launches:
            groups[a.correlation].append(a)
    shapes = defaultdict(list)
    for correlation, graph in groups.items():
        kernels = [a for a in graph if a.kind not in ("gpu_memcpy", "gpu_memset")]
        if kernels:
            signature = (len(kernels), kernels[0].name, kernels[-1].name)
            shapes[signature].append((kernels[0].start, correlation))
    diagnostics = [{"nodes": sig[0], "launches": len(v), "first_kernel": sig[1], "last_kernel": sig[2]}
                   for sig, v in sorted(shapes.items(), key=lambda item: -len(item[1]))[:8]]
    data = {"runtime_graph_launches": len(launches), "gpu_correlated_launches": len(groups),
            "common_replay_shapes": diagnostics}
    if anchor:
        regex = re.compile(anchor)
        matches = [a for a in rows if regex.search(a.name)]
        if len({a.name for a in matches}) != 1:
            raise ValueError("explicit GPU step anchor must match one exact kernel name")
        data.update(method="operator-verified repeating GPU kernel", anchor=matches[0].name)
        return [a.start for a in matches], data
    # One correlated large graph per unique enclosing step is strong evidence.
    # Without annotations, this identifies replay periods only, not logical tokens.
    candidates = [(sig, v) for sig, v in shapes.items() if len(v) >= 3 and sig[0] >= 4]
    if not candidates:
        data["method"] = "unresolved"
        return [], data
    sig, members = max(candidates, key=lambda pair: (pair[0][0],len(pair[1])))
    members = sorted(members)
    owners = []
    for _, corr in members:
        launch_t, _, tid = launches[corr]
        owned = [(name, start) for name, start, stop, thread, cat in annotations
                 if cat == "user_annotation" and thread == tid and start <= launch_t < stop
                 and ("ProfilerStep" in name or EXECUTE.match(name) or "decode" in name.lower() or "prefill" in name.lower())]
        # Prefer a ProfilerStep annotation with an actual numbered iteration.
        owned.sort(key=lambda x: ("ProfilerStep" not in x[0], -x[1]))
        owners.append(owned[0] if owned else None)
    data.update(method="GPU first kernel of equal-shape correlated CUDA graph",
                median_graph_nodes=sig[0], graph_instances=len(members),
                one_graph_per_observed_cpu_step=all(owners) and len(set(owners)) == len(owners),
                enclosing_annotations=[o[0] if o else None for o in owners])
    return [t for t,_ in members], data


def analyze(path, rank, scenario, anchor):
    device, rows, launches, runtime, labels, annotations, graph_metadata = collect(path)
    regions = worker_regions(rows, runtime, annotations)
    device_regions = gpu_marked_regions(annotations, rows)
    starts, method = steps(rows, launches, annotations, anchor)
    target = {"c1":1, "c4":4}.get(scenario)
    selection = [x for x in regions if not x["context_tokens"] and x["generation_requests"] == target
                 and x["generation_tokens"] == target]
    # Consecutive marked iterations only. Groups with fewer than four linked
    # kernels can be a host-copy/side-stream prefix of an untraced replay.
    observed = [r for r in selection if r["correlated_gpu_kernel_count"] >= 4]
    if len(observed) >= 3 and all(b["cpu_index"] == a["cpu_index"] + 1
                                 for a,b in zip(observed,observed[1:])):
        candidate = [r["first_gpu_kernel_us"] for r in observed]
        if all(y>x for x,y in zip(candidate,candidate[1:])):
            starts = candidate
            method.update(method="first linked GPU kernel of consecutive marked vLLM worker steps",
                          matched_generation_requests=target, matched_generation_tokens=target)
    if "matched_generation_requests" not in method and target is not None and len(device_regions) >= 3:
        if all(x["context_tokens"]==0 and x["generation_tokens"]==target and x["generation_requests"]==target
               for x in device_regions):
            starts = [r["first_activity_us"] for r in device_regions]
            method.update(method="consecutive vLLM GPU activity annotations on dominant kernel stream",
                          matched_generation_requests=target, matched_generation_tokens=target)
    total = timeline(rows, rows[0].start, max(a.end for a in rows), 16)
    windows = [timeline(rows, begin, end, 0) for begin, end in zip(starts, starts[1:]) if end > begin]
    periods = [w["duration_us"] for w in windows]
    steady = list(range(len(windows)))
    if periods:
        center = median(periods)
        mad = median(abs(x-center) for x in periods)
        steady = [i for i,p in enumerate(periods) if abs(p-center) <= max(.25*center, 4*1.4826*mad)]
    name_time = Counter()
    call_counts = Counter()
    for i in steady:
        begin, end = starts[i:i+2]
        for row in rows:
            if row.start >= end:
                break
            if row.end > begin:
                name_time[row.name] += min(row.end,end) - max(row.start,begin)
                call_counts[row.name] += 1
    top_steady = [{"name":name, "mean_sum_us_per_observed_period":total / len(steady),
                   "mean_activity_intersections_per_period":call_counts[name]/len(steady)}
                  for name,total in name_time.most_common(12)]
    return {"rank": rank, "role": f"TP{rank}/EP{rank}", "file": path.name, "cuda_device_seen": device,
            "scenario": scenario, "gpu_streams": sorted(str(v) for v in {r.stream for r in rows}),
            "positive_graph_metadata_fields": dict(graph_metadata), "annotation_counts": dict(labels.most_common(30)),
            "full_observed_gpu_trace": total, "largest_all_stream_idle_gaps": gap_neighbors(rows),
            "replay_boundaries": method, "worker_step_annotations":regions, "gpu_step_annotations":device_regions,
            "complete_replay_periods": len(windows), "period_us_all": stats(periods),
            "steady_selection": "within max(25% median, 4 scaled MAD); edges use two observed starts",
            "outlying_period_indices": sorted(set(range(len(windows))) - set(steady)),
            "top_kernel_names_in_steady_periods":top_steady,
            "steady_period_metrics": {k: stats(windows[i][k] for i in steady) for k in
                ("duration_us", "busy_union_us", "idle_us", "collective_only_us", "collective_with_other_us")},
            "periods": windows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--scenario", required=True, choices=["c1","c4","prefill"])
    p.add_argument("--anchor", help="operator-validated regex for one GPU kernel executed once per measured step")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    paths = {}
    for path in sorted(args.directory.glob("*.json*")):
        match = re.search(r"(?:^|[_-])rank(\d+)(?:\.|[_-])", path.name)
        if not match:
            continue
        rank = int(match[1])
        if rank not in range(8) or rank in paths:
            p.error(f"duplicate or invalid rank {rank}")
        paths[rank] = path
    if not paths:
        p.error("no per-rank .json/.json.gz traces found")
    ranks = [analyze(path, n, args.scenario, args.anchor) for n,path in sorted(paths.items())]
    output = {"scenario":args.scenario,"observed_ranks": sorted(paths), "missing_ranks": sorted(set(range(8))-paths.keys()),
              "time_unit":"microseconds", "ranks":ranks,
              "limitations":["A correlated CUDA graph replay can cover only part of a logical model step. No tokens/s are inferred.",
                             "Name families are heuristic. Durations of overlapping kernels, streams and ranks cannot be added.",
                             "Collective-only GPU intervals do not establish exposed critical-path wait or physical link bandwidth.",
                             "Profiler timing includes measurement overhead. Rank periods are not globally aligned.",
                             "The prefill capture may include later decode; whole-trace totals mix marked phases."]}
    output["range_of_rank_median_replay_us"] = stats(r["period_us_all"]["p50"] for r in ranks if r["complete_replay_periods"])
    args.output.write_text(json.dumps(output,indent=2)+"\n")


if __name__ == "__main__":
    main()
