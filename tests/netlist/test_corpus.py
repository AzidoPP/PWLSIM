"""Every checked-in input has a separate native API oracle and an independent physical reference."""
from pathlib import Path

import numpy as np

from tests.support import bars
from .checks import agree, close, run
from .corpus_reference import reference_cases
import pwlsim as P
from pwlx.netlist import elaborate, load, simulate

CORPUS = Path(__file__).resolve().parent / "corpus"


def compare(name, case):
    deck = elaborate(load(CORPUS / (name+".cir")))
    actual = simulate(deck, nsamp=32)
    s = case.probe
    if case.kind == "ac":
        ref = P.ac_analysis(case.circuit, case.frequency, drive=case.drive)
        # netlist path vs native API: bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py)
        agree(actual.f, ref.f, what="frequencies")
        agree(actual.value(s), ref.value(s), what=s)
        return close(actual.value(s), case.expected)
    direct = P.Simulator(case.circuit, case.period, case.gates)
    if case.segments:
        refs = []
        for a,b,level in case.segments:
            case.circuit.set(case.source,level)
            refs.append(direct.transient(b,t0=a,nsamp=32))
    elif case.kind == "steady":
        refs = [direct.steady_state(nsamp=32)]
    else:
        refs = [direct.transient(case.stop,nsamp=32)]
    rs = case.ref_probe or s
    tt, yy = actual.samples(s)
    # netlist path vs native API: bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py)
    ry = np.concatenate([r.samples(rs)[1] for r in refs])
    agree(tt, np.concatenate([r.samples(rs)[0] for r in refs]), what="sample times")
    agree(yy, ry, what=s)
    agree(actual.value(s, "end"), refs[-1].value(rs, "end"), scale=bars.scale_of(yy, ry), what=s+" end")
    if case.metric == "avg":
        value = actual.avg(s)
    else:
        value = actual.value(s, "end")
    # The resonant secondary has zero mean by volt-second balance; normalize
    # the residual to the bridge's 12 V bus. Other references are nonzero.
    return close(value, case.expected, scale=12. if name=="resonant_halfbridge" else None)


def _checks():
    cases = reference_cases()
    paths = {p.stem for p in CORPUS.glob("*.cir")}
    assert paths == cases.keys(), (paths-cases.keys(), cases.keys()-paths)
    for name in sorted(cases):
        def check(n=name):
            return compare(n, cases[n])
        check.__name__ = "corpus_" + name
        yield check


TESTS = list(_checks())

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
