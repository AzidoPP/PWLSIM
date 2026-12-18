"""Command-line front door for JSON-defined range studies."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from pwlx import netlist

from .execution import SweepPlan, SweepRunner
from .parameters import CoupledParameter, Parameter, ParameterSpace
from .store import ResultStore


def _load_callable(spec):
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError("callable must be written as module:function")
    module, name = spec.split(":", 1)
    return getattr(importlib.import_module(module), name)


def _space(data):
    parameters = [Parameter(**item) for item in data.get("parameters", ())]
    coupled = [CoupledParameter(name=item["name"], depends_on=tuple(item["depends_on"]),
                                function=_load_callable(item["function"]),
                                kind=item.get("kind", "operating"), unit=item.get("unit", ""))
               for item in data.get("coupled", ())]
    return ParameterSpace(parameters, coupled=coupled)


def _netlist_solver(plan, space):
    source = plan.get("netlist")
    if source is None:
        raise ValueError("plan needs netlist or solver")
    path = Path(source)
    text = path.read_text(encoding="utf-8") if path.exists() else str(source)
    document = netlist.parse(text, filename=str(path) if path.exists() else "<plan>")
    precision = plan.get("precision")           # the plan states the Simulator's precision, else PWLSIM_PRECISION

    def solve(point):
        deck = netlist.elaborate(document, point)
        result = netlist.simulate(deck, precision=precision)
        return {"result": result, "quantities": netlist.measurements(deck, result)}
    return solve


def load_plan(path):
    path = Path(path)
    plan = json.loads(path.read_text(encoding="utf-8"))
    space = _space(plan)
    solve = _load_callable(plan["solver"]) if plan.get("solver") else _netlist_solver(plan, space)
    measure = _load_callable(plan["measure"]) if plan.get("measure") else None
    analysis = plan.get("analysis", {})
    points = plan.get("points")
    if points is None:
        names = analysis.get("parameters")
        points = space.grid(names)
    else:
        points = [space.resolve(point) for point in points]
    outputs = tuple(analysis.get("outputs", ()))
    provenance = str(plan.get("provenance", f"plan:{path.resolve()}"))
    return plan, space, solve, measure, SweepPlan(space, tuple(points), outputs, provenance)


def run_plan(path, *, lane=0, lanes=1):
    plan, space, solve, measure, sweep_plan = load_plan(path)
    output = plan.get("outputs", {})
    database = output.get("sqlite", output.get("store", "sweep.sqlite"))
    database = Path(path).parent / database if not Path(database).is_absolute() else Path(database)
    with ResultStore(database, provenance=sweep_plan.provenance) as store:
        runner = SweepRunner(solve, measure=measure, space=space,
                             provenance=sweep_plan.provenance, store=store)
        result = runner.run(plan=sweep_plan, lane=lane, lanes=lanes)
        csv_path = output.get("csv")
        if csv_path:
            csv_path = Path(path).parent / csv_path if not Path(csv_path).is_absolute() else Path(csv_path)
            store.export_csv(csv_path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a pwlx range study from a JSON plan")
    parser.add_argument("plan", help="JSON plan containing netlist/solver, parameters and outputs")
    parser.add_argument("--lane", type=int, default=0, help="zero-based lane index")
    parser.add_argument("--lanes", type=int, default=1, help="number of independent lanes")
    args = parser.parse_args(argv)
    result = run_plan(args.plan, lane=args.lane, lanes=args.lanes)
    print(f"solves={result.solves} successes={len(result.successful)} failures={len(result.failures)} "
          f"boundaries={len(result.boundaries)} folds={len(result.folds)}")
    return 0 if not result.failures else 2


__all__ = ["load_plan", "main", "run_plan"]
