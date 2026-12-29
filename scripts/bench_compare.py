#!/usr/bin/env python3
"""Compare core benchmark results with the checked-in CI baseline.

Used by `.github/workflows/bench.yml`. Reads every `<bench>.<n>.json` in
`--current-dir`, keeps the best value per metric (highest recall, lowest
time), writes a summary, and exits 1 when a metric regresses past the
thresholds in `benchmarks/core/bench_thresholds.json`:

* recall: fails when it drops by more than `recall_max_drop` (absolute)
* time (p50 latency, batch wall time): fails when more than
  `time_max_slowdown` slower (relative)

The baseline file is never written by this script's compare mode. To refresh
it, download the `bench-results` artifact of a green run and commit its
`summary.json` as `benchmarks/core/results/ci_baseline.json` (CONTRIBUTING.md).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_SEL = re.compile(r"^([A-Za-z0-9_]+)\[([A-Za-z0-9_]+)=([^\]]+)\]$")


def lookup(doc: Any, path: str) -> float:
    """Resolve `a.b`, and `runs[mode=growth].x` list selectors."""
    cur = doc
    for part in path.split("."):
        m = _SEL.match(part)
        if m:
            key, field, want = m.groups()
            items = cur[key]
            matches = [it for it in items if str(it.get(field)) == want]
            if len(matches) != 1:
                raise KeyError(f"{path}: expected one item with {field}={want}, got {len(matches)}")
            cur = matches[0]
        else:
            cur = cur[part]
    if isinstance(cur, bool) or not isinstance(cur, (int, float)):
        raise TypeError(f"{path}: not a number")
    return float(cur)


def metric_id(m: Dict[str, str]) -> str:
    return f"{m['bench']}:{m['path']}"


def summarize(thresholds: Dict[str, Any], current_dir: Path) -> Dict[str, Any]:
    values: Dict[str, float] = {}
    samples: Dict[str, List[float]] = {}
    for m in thresholds["metrics"]:
        files = sorted(current_dir.glob(f"{m['bench']}.*.json"))
        if not files:
            raise FileNotFoundError(f"no {m['bench']}.*.json in {current_dir}")
        got = [lookup(json.loads(f.read_text(encoding="utf-8")), m["path"]) for f in files]
        mid = metric_id(m)
        samples[mid] = got
        values[mid] = max(got) if m["kind"] == "recall" else min(got)
    return {"values": values, "samples": samples}


def compare(
    thresholds: Dict[str, Any], baseline: Dict[str, Any], summary: Dict[str, Any]
) -> List[str]:
    failures: List[str] = []
    base_vals = baseline.get("values", {})
    max_drop = float(thresholds["recall_max_drop"])
    max_slow = float(thresholds["time_max_slowdown"])
    for m in thresholds["metrics"]:
        mid = metric_id(m)
        cur = summary["values"][mid]
        if mid not in base_vals:
            failures.append(f"{mid}: no baseline value")
            continue
        base = float(base_vals[mid])
        if m["kind"] == "recall":
            ok = cur >= base - max_drop
            detail = f"recall {cur:.4f} vs baseline {base:.4f} (max drop {max_drop})"
        elif m["kind"] == "time":
            limit = base * (1.0 + max_slow)
            ok = cur <= limit
            change = (cur / base - 1.0) * 100.0 if base > 0 else 0.0
            detail = f"{cur:.6g}s vs baseline {base:.6g}s ({change:+.1f}%, limit +{max_slow * 100:.0f}%)"
        else:
            raise ValueError(f"{mid}: unknown kind {m['kind']!r}")
        print(f"{'ok  ' if ok else 'FAIL'} {mid}: {detail}")
        if not ok:
            failures.append(f"{mid}: {detail}")
    return failures


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--thresholds", type=Path, default=Path("benchmarks/core/bench_thresholds.json"))
    ap.add_argument("--baseline", type=Path, default=Path("benchmarks/core/results/ci_baseline.json"))
    ap.add_argument("--current-dir", type=Path, required=True)
    ap.add_argument("--summary-out", type=Path, help="Write the best-of summary here (baseline format)")
    ap.add_argument("--runner", default="", help="Runner label stored in the summary")
    args = ap.parse_args(argv)

    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    summary = summarize(thresholds, args.current_dir)
    if args.runner:
        summary["runner"] = args.runner
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if not args.baseline.is_file():
        print(f"FAIL no baseline at {args.baseline}; commit a summary.json from a green run first")
        return 1
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    failures = compare(thresholds, baseline, summary)
    if failures:
        print(f"\n{len(failures)} benchmark regression(s) past thresholds:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nall benchmark metrics within thresholds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
