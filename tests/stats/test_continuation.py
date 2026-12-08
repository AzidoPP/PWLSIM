"""Bifurcation locations from a solvable map, a period-two branch and a physical tank."""
import math
import sys
from ._check import check, run
import numpy as np
from .circuits import buck_model, tank_model
from pwlx.stats import continue_branch, continue_gain, continue_periodic


def test_simple_fold():
    """F=x+p-x² has p=x² as its fixed-point branch, with a quadratic fold at (0,0).
    Along increasing arclength from x=.5 towards the origin, dp/ds changes sign.
    """
    def mapping(x, p):
        return x+p-x*x, np.array([[1-2*x[0]]]), np.ones(1)
    b = continue_branch(mapping, [.5], .25, state_scale=[1], parameter_scale=1., direction=-1,
                        ds=.065, steps=21, event_tol=1e-10)
    if b.status != "complete" or [e.kind for e in b.events] != ["fold"] or b.state[-1, 0] >= 0:
        raise AssertionError(f"fold tracking failed: {b.status}, {b.events}")
    event = b.events[0]
    return max(check(b.parameter, b.state[:,0]**2, 1e-10, 1.),
               check([event.state[0], event.parameter], [0., 0.], 1e-9, 1.))


def test_period_doubling():
    """The nonzero logistic fixed point is 1-1/p with multiplier 2-p. Its flip at
    p=3 creates the two-cycle (p+1 +/- sqrt((p-3)(p+1)))/(2p).
    """
    def mapping(x, p):
        return p*x*(1-x), np.array([[p*(1-2*x[0])]])
    b = continue_branch(mapping, [1-1/2.7], 2.7, state_scale=[1], parameter_scale=1.,
                        ds=.052, steps=15, event_tol=1e-10)
    if b.status != "complete" or [e.kind for e in b.events] != ["period-doubling candidate"]:
        raise AssertionError(f"flip tracking failed: {b.status}, {b.events}")
    event = b.events[0]
    p = b.parameter[-1]
    x, y = (p+1+np.array([-1, 1])*np.sqrt((p-3)*(p+1)))/(2*p)
    return max(check(b.state[:,0], 1-1/b.parameter, 1e-10),
               check(event.parameter, 3., 1e-9), check(event.multipliers, [-1.], 1e-9),
               check([mapping(np.array([x]), p)[0][0], mapping(np.array([y]), p)[0][0]],
                     [y, x], 1e-13))


def test_driven_branch():
    """For RL PWM every perturbation decays by exp(-R*T/L) per cycle and i0 is
    proportional to drive amplitude. Both identities hold across a source sweep.
    """
    m = buck_model()
    b = continue_periodic(m, "U", state_scale=[4.], ds=.07, steps=4)
    ref = math.exp(-3/(500*.012))
    if b.status != "complete" or b.events:
        raise AssertionError("incorrect event on a regular linear circuit branch")
    return max(check(b.state[:,0], b.state[0,0]*b.parameter/12., 1e-11),
               check(b.multipliers[:,0], np.full(len(b.state), ref), 1e-12))


def test_tank_gain_fold():
    """On the periodic tank branch G=R/|R+j(wL-1/wC)|. For prescribed gain <1
    there are two frequencies. At f0 the inverse operating condition folds, with
    G=1 and dG/df=0. The bare driven PSS itself remains isolated and damped.
    """
    m = tank_model()
    p = m.parameters.named()
    m.measures = {"gain": lambda r: np.pi*abs(r.fourier("R.v", 1)[1])/p["U"]}
    b = continue_gain(m, "f", "gain", state_scale=[4., 45.], target_scale=1.,
                      ds=.075, steps=20, event_tol=3e-9)
    if b.status != "complete" or [e.kind for e in b.events] != ["fold"]:
        raise AssertionError(f"unexpected physical gain branch {b.status}: {b.events}")
    e = b.events[0]
    f = b.state[:, -1]
    w = 2*np.pi*f
    formula = p["R"]/abs(p["R"]+1j*(w*p["L"]-1/(w*p["C"])))
    f0 = .5/np.pi/np.sqrt(p["L"]*p["C"])
    if not f[0] < f0 < f[-1]:
        raise AssertionError("both frequency branches are required")
    return max(check(b.parameter, formula, 1e-9), check(e.state[-1], f0, 1e-8),
               check(e.parameter, 1., 1e-9))


if __name__ == "__main__":
    raise SystemExit(run(sys.modules[__name__]))
