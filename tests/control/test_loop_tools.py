"""Sampled buck and mode-block transfer functions against live SIMPLIS and PLECS measurements, the mode blocks also
against ngspice (tests/xval/mode_blocks.py: each tool's bar from its refinement ladder, compare.tool_bar)."""
from pathlib import Path
import tempfile

import numpy as np

from ._checks import Skip, main, scratch
from tests.xval import mode_blocks, sampled_loop
from tests.xval.compare import tool_bar
from tests.xval.metrics import complex_bars
from tests.xval.pcm_sliding import available_tools
from pwlsim._cpp_backend import resolve_backend


def _compare(check, tool, label, engine, measured, bar):
    if not np.size(engine) or not np.all(np.isfinite(bar)):
        raise AssertionError(f"{label}: missing response or invalid refinement")
    if tool == "simplis":
        db, degrees = complex_bars(measured, bar, fx=True)
        ratio = engine / measured
        check.near(20*np.log10(abs(ratio)), np.zeros_like(db), scale=db, tol=1., label=label+" dB")
        check.near(np.angle(ratio, deg=True), np.zeros_like(degrees), scale=degrees, tol=1., label=label+" phase")
    else:
        if not np.all(abs(engine-measured) <= bar):
            raise AssertionError(f"{label}: deviation {abs(engine-measured)} outside {bar}")
        check.near(abs(engine-measured), np.zeros_like(bar), scale=np.where(bar > 0, bar, 1.), tol=1., label=label)


def _modes(check, tool, folder):
    for case in mode_blocks.DECKS:
        freqs, levels, _, scale, reltol = getattr(mode_blocks, tool)(case, folder)
        coarse, fine = levels[:2]
        _compare(check, tool, case, mode_blocks.engine(case, freqs), fine,
                 tool_bar(tool, abs(fine-coarse), scale, reltol=reltol))


def _loops(check, tool):
    handles, missing = available_tools((tool,))
    if tool in missing:
        raise Skip(missing[tool])
    with tempfile.TemporaryDirectory(dir=scratch, ignore_cleanup_errors=True) as work:
        folder = Path(work)
        if tool != "ngspice":
            orbit, pred = sampled_loop.engine(resolve_backend())
            for probe in ("analog", "digital"):
                values, bar, _ = sampled_loop.tool_values(tool, handles[tool], folder, probe, orbit)
                _compare(check, tool, probe, pred[probe], values, bar)
        _modes(check, tool, folder)


def test_loop_simplis(check):
    _loops(check, "simplis")


def test_loop_plecs(check):
    _loops(check, "plecs")


def test_modes_ngspice(check):
    _loops(check, "ngspice")


if __name__ == "__main__":
    main(__name__)
