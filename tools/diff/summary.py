"""Combine disjoint seed batches without double-counting a repeated seed."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def summarize(folder):
    groups = defaultdict(list)
    seen = set()
    for path in sorted(folder.glob("seeds-*.csv")):
        with path.open(encoding="utf-8",newline="") as f:
            for row in csv.DictReader(f):
                seed = int(row["seed"])
                if seed in seen:
                    raise ValueError(f"duplicate seed {seed} in {path}")
                seen.add(seed)
                groups[row["mix"]].append(row)
    if not seen:
        raise ValueError("no seed rows")
    summaries = []
    for mix,rows in sorted(groups.items()):
        passed = sum(r["status"]=="pass" for r in rows)
        def maximum(col):
            return max((float(r[col]) for r in rows if r.get(col)),default=None)
        summaries.append(dict(mix=mix,circuits=len(rows),passed=passed,findings=len(rows)-passed,
                              pass_pct=100*passed/len(rows),state_events=sum(int(r["state_events"] or 0) for r in rows),
                              max_normalized_error=maximum("worst"),max_error_over_estimate=maximum("ratio"),
                              max_refinement_delta=maximum("ref_delta"),max_settling_periods=int(maximum("settle_periods") or 0)))
    return summaries


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    rows=summarize(args.folder)
    with (args.folder/"summary.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        val=r["max_error_over_estimate"]
        print(f"{r['mix']:20} {r['passed']}/{r['circuits']}  max |error|/estimate "
              + (f"{val:.3g}" if val is not None else "no numeric return"))
