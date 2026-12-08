"""Inventory the installed SIMPLIS example schematics without starting SIMetrix."""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

from pwlx import toolpaths
from pwlx.netlist import read_sxsch


PRIORITY = ("SIMPLIS Tutorial", "Manual_Examples", "Analysis Modes", "Boost_Converter",
            "LLC", "PWL Devices", "Self-Oscillating-Converter", "PFC")


def _decode(text: str) -> str:
    return text.replace(r"\n", "\n").replace(r"\r", "\r")


def _analysis(text: str) -> str:
    body = _decode(text).upper()
    return ",".join(name for name in ("POP", "AC", "TRAN") if re.search(rf"(?m)^\s*\.?{name}\b", body))


def _model_counts(document):
    result = Counter()
    for instance in document.instances:
        symbol = document.symbol_for(instance)
        model = (instance.property("MODEL") or (symbol.property("MODEL") if symbol else None) or "").strip().upper()
        if model:
            result[model] += 1
    return result


def scan(root: Path):
    rows = []
    for path in sorted(root.rglob("*.sxsch")):
        document = read_sxsch(path)
        rel = path.relative_to(root)
        folder = rel.parts[0] if len(rel.parts) > 1 else "<root>"
        models = _model_counts(document)
        rows.append({
            "folder": folder,
            "file": str(rel).replace("\\", "/"),
            "instances": len(document.instances),
            "symbols": len(document.symbols),
            "wires": len(document.wires),
            "analyses": _analysis(document.simulator_text),
            "simulator": _decode(document.simulator_text).splitlines()[-1] if document.simulator_text else "",
            "models": " ".join(f"{key}:{value}" for key, value in sorted(models.items())),
            "connectivity_ok": document.connectivity().ok,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None,
                        help="SIMPLIS example folder (default: <SIMPLIS install>/support/examples/SIMPLIS, pwlx.toolpaths)")
    parser.add_argument("--csv", type=Path, default=Path("tmp/official_inventory.csv"))
    args = parser.parse_args()
    root = args.root or toolpaths.simplis_examples()
    if root is None:
        print("SKIP inventory_sxsch: %s" % (toolpaths.skip_reason("simplis_examples"),))
        return
    rows = scan(root)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    by_folder = defaultdict(list)
    for row in rows:
        by_folder[row["folder"]].append(row)
    print(f"found={len(rows)} csv={args.csv}")
    for folder in sorted(by_folder):
        group = by_folder[folder]
        analyses = Counter(row["analyses"] or "<none>" for row in group)
        print(f"{folder}\t{len(group)}\t{dict(sorted(analyses.items()))}\tconnectivity_ok={sum(row['connectivity_ok'] for row in group)}")
    print("priority")
    for folder in PRIORITY:
        group = by_folder.get(folder, [])
        print(f"{folder}\t{len(group)}\t{sum(bool(row['analyses']) for row in group)}\tconnectivity_ok={sum(row['connectivity_ok'] for row in group)}")


if __name__ == "__main__":
    main()
