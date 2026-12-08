"""Compare two outputs of one extension suite case by case and line by line.

A case block is a status line (PASS / FAIL / SKIP / XFAIL / XPASS ...) and the indented lines that follow it
(failing observables, --details measurements). Wall-clock tokens are removed from status lines; everything else
(status, worst error, quantity, tolerance, every observable's error, obtained value, reference and scale, exception
text) must match byte for byte. Prints the differing cases and returns 1 when any case differs or is missing.

    python -B -m tests.integration.compare_suite_logs reference.log candidate.log [--ignore REGEX ...]
"""
import argparse
import re
import sys
from pathlib import Path

STATUS = re.compile(r"^\s*(PASS|FAIL|SKIP|XFAIL|XPASS|ERROR)\b\s+(\S+)")
TIMING = [re.compile(r"(?<=\s)\d+(?:\.\d+)?(?:e[+-]?\d+)? ?(?:s|ms)\b(?=\s|$|,|\))"),
          re.compile(r"\b(?:elapsed|wall|cpu|seconds?)\s*[:=]?\s*\d+(?:\.\d+)?(?:e[+-]?\d+)?", re.I)]


def blocks(path, ignore):
    cases, order, current = {}, [], None
    for raw in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw.rstrip()
        # Wall-clock tokens are removed from status lines only; detail lines are compared in full
        # (a module that prints timings there passes --ignore).
        for pattern in (TIMING if STATUS.match(line) else []) + ignore:
            line = pattern.sub("<t>", line)
        match = STATUS.match(line)
        if match:
            key = match.group(2)
            n = 1
            while key in cases:  # repeated names keep their order
                n += 1
                key = f"{match.group(2)}#{n}"
            current = key
            cases[key] = [line.strip()]
            order.append(key)
        elif current and raw.startswith((" ", "\t")) and line.strip():
            cases[current].append(line.strip())
        else:
            current = None
    return cases, order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--ignore", action="append", default=[], help="extra regex removed from every line")
    args = parser.parse_args()
    ignore = [re.compile(p) for p in args.ignore]
    ref, order = blocks(args.reference, ignore)
    new, _ = blocks(args.candidate, ignore)
    missing = [k for k in order if k not in new]
    extra = [k for k in new if k not in ref]
    changed = [k for k in order if k in new and ref[k] != new[k]]
    status = lambda block: block[0].split()[0]
    flips = [k for k in changed if status(ref[k]) != status(new[k])]
    for k in changed:
        print(f"== {k}" + ("  STATUS " + status(ref[k]) + " -> " + status(new[k]) if k in flips else ""))
        a, b = ref[k], new[k]
        for line in a:
            if line not in b:
                print("  - " + line)
        for line in b:
            if line not in a:
                print("  + " + line)
    for k in missing:
        print(f"== {k}  MISSING in candidate")
    for k in extra:
        print(f"== {k}  EXTRA in candidate")
    count = lambda cases, s: sum(status(v) == s for v in cases.values())
    print(f"reference {len(ref)} cases ({count(ref, 'PASS')} PASS, {count(ref, 'FAIL')} FAIL); "
          f"candidate {len(new)} cases ({count(new, 'PASS')} PASS, {count(new, 'FAIL')} FAIL); "
          f"identical {len(ref) - len(changed) - len(missing)}, changed {len(changed)} "
          f"(status flips {len(flips)}), missing {len(missing)}, extra {len(extra)}")
    return int(bool(changed or missing or extra))


if __name__ == "__main__":
    sys.exit(main())
