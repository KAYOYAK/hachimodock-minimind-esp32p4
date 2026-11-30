#!/usr/bin/env python3
"""Summarise /bench runs from a captured serial log.

Two input formats are accepted in the same file:

  bench: 8 steps in 12897.7 ms => 1612.21 ms/token (0.620 tok/s)
  bench: gemv=12599.7 ms, 1574.96 ms/token, r=0.977, weight_MBps=2.3
  TELEM {"run_id":"...","phase":"bench",...}

The second line is optional and is attached to the preceding run. Its
weight_MBps value is computed over the whole run rather than per step, so it is
reported as-is but flagged; the per-step bandwidth comes from TELEM records
(`weight_mbps`), which is what the OS-side firmware emits.

Usage:
  python tools/bench_report.py <log> [--label NAME]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys

RE_RUN = re.compile(
    r"bench:\s+(\d+)\s+steps in\s+([0-9.]+)\s+ms =>\s+([0-9.]+)\s+ms/token"
)
RE_GEMV = re.compile(
    r"bench:\s+gemv=([0-9.]+)\s+ms,\s+([0-9.]+)\s+ms/token,\s+r=([0-9.]+),\s+weight_MBps=([0-9.]+)"
)


def parse(path: str):
    runs = []
    telem = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            m = RE_RUN.search(line)
            if m:
                runs.append(
                    {
                        "steps": int(m.group(1)),
                        "total_ms": float(m.group(2)),
                        "ms_per_token": float(m.group(3)),
                        "gemv_ms": None,
                        "gemv_ms_per_token": None,
                        "r": None,
                        "weight_MBps_raw": None,
                    }
                )
                continue
            m = RE_GEMV.search(line)
            if m and runs:
                runs[-1]["gemv_ms"] = float(m.group(1))
                runs[-1]["gemv_ms_per_token"] = float(m.group(2))
                runs[-1]["r"] = float(m.group(3))
                runs[-1]["weight_MBps_raw"] = float(m.group(4))
                continue
            if line.startswith("TELEM {"):
                try:
                    telem.append(json.loads(line[len("TELEM "):]))
                except json.JSONDecodeError:
                    pass
    return runs, telem


def report(path: str, label: str) -> int:
    runs, telem = parse(path)
    if not runs and not telem:
        print(f"no bench/TELEM records in {path}", file=sys.stderr)
        return 1

    print(f"== {label} ({path}) ==")
    for i, r in enumerate(runs, 1):
        extra = ""
        if r["r"] is not None:
            extra = f"  gemv={r['gemv_ms']:.1f} ms  r={r['r']:.3f}  raw_MBps={r['weight_MBps_raw']:.1f}"
        print(f"  run{i} ({r['steps']} steps): {r['ms_per_token']:.2f} ms/token{extra}")

    for n in sorted({r["steps"] for r in runs}):
        vals = [r["ms_per_token"] for r in runs if r["steps"] == n]
        if not vals:
            continue
        spread = max(vals) - min(vals)
        print(
            f"  [{n}-step] n={len(vals)} mean={statistics.mean(vals):.2f} "
            f"median={statistics.median(vals):.2f} spread={spread:.2f} ms "
            f"({spread / statistics.mean(vals) * 100:.3f}%)"
        )

    if telem:
        by_phase: dict[str, list[dict]] = {}
        for rec in telem:
            by_phase.setdefault(rec.get("phase", "?"), []).append(rec)
        for phase, recs in by_phase.items():
            totals = [r["total_us"] for r in recs if "total_us" in r]
            bws = [r["weight_mbps"] for r in recs if "weight_mbps" in r]
            core = sorted({r.get("core") for r in recs if "core" in r})
            if not totals:
                continue
            print(
                f"  [TELEM {phase}] n={len(totals)} "
                f"median={statistics.median(totals) / 1000:.2f} ms "
                f"spread={(max(totals) - min(totals)) / 1000:.2f} ms "
                f"bw_median={statistics.median(bws) if bws else float('nan'):.1f} MB/s "
                f"core={core}"
            )

    # The line the paper side asked to be filled in.
    eight = [r["ms_per_token"] for r in runs if r["steps"] == 8]
    if eight:
        print(f"  FILL: mean of {len(eight)} x /bench 8 = {statistics.mean(eight):.2f} ms")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log")
    ap.add_argument("--label", default="log")
    args = ap.parse_args()
    return report(args.log, args.label)


if __name__ == "__main__":
    raise SystemExit(main())
