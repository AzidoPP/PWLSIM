"""Compatibility import for the analysis test-plan runner."""

from .testplan import PlanResult, PlanTest, parse_plan, run_plan

__all__ = ["PlanResult", "PlanTest", "parse_plan", "run_plan"]
