"""Command-line entry point for a JSON or text test plan."""

from __future__ import annotations

import argparse
import importlib
import json

from .testplan import run_plan


def _callable(spec):
    module, name = spec.split(":", 1)
    return getattr(importlib.import_module(module), name)


def main(argv=None):
    parser = argparse.ArgumentParser(description="run a PWLX analysis test plan")
    parser.add_argument("plan")
    parser.add_argument("--runner", required=True, help="module:function receiving a PlanTest")
    parser.add_argument("--csv")
    parser.add_argument("--text")
    args = parser.parse_args(argv)
    result = run_plan(args.plan, runner=_callable(args.runner), output_csv=args.csv,
                      output_text=args.text)
    print(result.text())
    return 0 if result.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
