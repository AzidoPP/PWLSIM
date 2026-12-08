"""First-class parameter sweeps, continuation and range-study analyses."""

from .parameters import CoupledParameter, Parameter, ParameterSpace, assumed, design, operating
from .store import ResultStore, canonical_point
from .execution import (ContinuationPolicy, Fold, ModeBoundary, SolveOutput, SweepFailure,
                        SweepPlan, SweepRecord, SweepResult, SweepRunner, available_memory_gb,
                        order_points, run_lanes, run_sweep)
from .analysis import (BandResult, CornerResult, LimitPoint, LimitResult, MapResult,
                       MonteCarloResult, OptimizationResult, SensitivityRow, SmallSignalSweep,
                       corner_search, loop_margin_analyser, map_2d, monte_carlo, optimize,
                       sensitivity, small_signal_sweep, sweep_1d, text_report, track_limit)

__all__ = [
    "BandResult", "ContinuationPolicy", "CornerResult", "CoupledParameter", "Fold",
    "LimitPoint", "LimitResult", "MapResult", "ModeBoundary", "MonteCarloResult", "Parameter",
    "ParameterSpace", "OptimizationResult", "ResultStore", "SensitivityRow", "SmallSignalSweep",
    "SolveOutput", "SweepFailure", "SweepPlan", "SweepRecord", "SweepResult", "SweepRunner",
    "available_memory_gb",
    "assumed", "canonical_point", "corner_search", "design", "loop_margin_analyser", "map_2d",
    "monte_carlo", "operating", "optimize", "order_points", "run_lanes", "run_sweep", "sensitivity",
    "small_signal_sweep", "sweep_1d", "text_report", "track_limit",
]
