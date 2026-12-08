"""Independent physical Monte Carlo/QMC convergence study, one serial batch per invocation.

Example: python -B -m tests.stats.ensemble tank sobol --first-seed 0 --replicates 4 --size 1024
Each line is one completed replicate. The fast runner checks the same independent laws
on small sets. Use separate invocations for larger campaigns on a shared machine.
"""
import argparse
import json
import math
import time

from ._check import check
import numpy as np
from scipy.integrate import quad
import pwlsim as P
from pwlx.stats import Parameter, Parameters, PeriodicModel, Tolerances, Uniform, evaluate_samples, sample_design
from pwlx.stats.examples import resonant_model
from .test_sampling import divider_cdf


def _divider_build(p):
    c = P.Circuit()
    c.V("drive", "in", "0", 1.)
    c.R("top", "in", "o", p["Rt"])
    c.R("bottom", "o", "0", p["Rb"])
    return P.Simulator(c, 1., steps=4)


def _fraction(r):
    return r.avg("bottom.v")


def _two_parameter_tank(p):
    c = P.Circuit()
    c.V("drive", "in", "0", 8.)
    c.SW("H", "in", "a", 0, P.INF, "hi")
    c.SW("S", "a", "0", 0, P.INF, "lo")
    c.L("L", "a", "b", p["L"])
    c.C("C", "b", "o", p["C"])
    c.R("R", "o", "0", 4.)
    return P.Simulator(c, 1/50e3, P.halfbridge(1/50e3, .5, names=("hi", "lo")), steps=24)


def _tank_gain(r):
    return abs(r.fourier("R.v", 1)[1]/r.fourier("v(a)", 1)[1])


def problem(case):
    if case == "divider":
        model = PeriodicModel(Parameters(Parameter("Rt", 1., "ohm"), Parameter("Rb", 1., "ohm")),
                              _divider_build, {"gain": _fraction}, nsamp=1)
        def reference(p):
            return p[:, 1]/p.sum(axis=1)
        return (model, Tolerances([Uniform(.8, 1.2)]*2), reference, (.46, .535),
                .5, divider_cdf(.535)-divider_cdf(.46))

    w, C0, R = 2*np.pi*50e3, 100e-9, 4.
    L0 = 1/(w*w*C0)
    spec = (.9, np.inf)
    delta = R/w*np.sqrt(.9**-2-1)
    if case == "tank":
        def reference(p):
            return 1/np.hypot(1., w*(p[:, 0]-L0)/R)
        a = w*.1*L0/R
        return (resonant_model(), Tolerances([Uniform(.9*L0, 1.1*L0)]), reference, spec,
                np.arcsinh(a)/a, delta/(.1*L0))

    model = PeriodicModel(Parameters(Parameter("L", L0, "H"), Parameter("C", C0, "F")),
                          _two_parameter_tank, {"gain": _tank_gain})
    la, lb, ca, cb = .88*L0, 1.12*L0, .92*C0, 1.08*C0
    laws = Tolerances([Uniform(la, lb), Uniform(ca, cb)])
    def reference(p):
        return 1/np.hypot(1., (w*p[:,0]-1/(w*p[:,1]))/R)
    # Integrate L analytically at fixed C. Split the C integral at every clipping kink.
    def passing(c):
        resonance = 1/(w*w*c)
        return max(0., min(lb, resonance+delta)-max(la, resonance-delta))/(lb-la)
    def inner_mean(c):
        X = 1/(w*c)
        return (np.arcsinh((w*lb-X)/R)-np.arcsinh((w*la-X)/R))*R/(w*(lb-la))
    breaks = [1/(w*w*v) for v in (la-delta, la+delta, lb-delta, lb+delta)]
    unit_breaks = [(v-ca)/(cb-ca) for v in breaks if ca < v < cb]
    mean = quad(lambda u: inner_mean(ca+u*(cb-ca)), 0., 1., epsabs=1e-13)[0]
    prob = quad(lambda u: passing(ca+u*(cb-ca)), 0., 1., points=unit_breaks, epsabs=1e-13)[0]
    return model, laws, reference, spec, mean, prob


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("case", choices=("tank", "tank2", "divider"))
    cmd.add_argument("design", choices=("mc", "sobol", "halton", "latin"))
    cmd.add_argument("--first-seed", type=int, default=0)
    cmd.add_argument("--replicates", type=int, default=1)
    cmd.add_argument("--size", type=int, default=512)
    args = cmd.parse_args()
    if args.size < 32 or args.size & (args.size-1) or args.replicates < 1:
        cmd.error("use a power-of-two sample count >=32 and a positive replicate count")
    model, law, reference, spec, mean, prob = problem(args.case)
    for seed in range(args.first_seed, args.first_seed+args.replicates):
        start = time.perf_counter()
        p = law.transform(sample_design(args.design, args.size, len(law.drivers), seed=seed))
        y = evaluate_samples(model, p, workers=1).require_complete()[:, 0]
        exact = reference(p)
        worst = check(y, exact, 1e-9)
        hit = (y >= spec[0]) & (y <= spec[1])
        if np.any(hit != ((exact >= spec[0]) & (exact <= spec[1]))):
            raise AssertionError("engine and independent reference disagree on classification")
        counts = (2**np.arange(5, args.size.bit_length()) if args.design != "latin"
                  else np.array([args.size]))
        print(json.dumps(dict(case=args.case, design=args.design, seed=seed, count=counts.tolist(),
                              mean_error=(np.cumsum(y)[counts-1]/counts-mean).tolist(),
                              yield_error=(np.cumsum(hit)[counts-1]/counts-prob).tolist(),
                              worst=worst, seconds=time.perf_counter()-start)), flush=True)


if __name__ == "__main__":
    main()
