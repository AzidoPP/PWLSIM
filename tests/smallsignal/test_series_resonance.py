"""Frequency-control reversal at the maximum rectified output of a series-resonant converter."""

from tests.support.numeric import finite_max
from ._support import np, run
from scipy.linalg import expm
from scipy.optimize import brentq
from pwlx.smallsignal.examples.llc import example


def mean_and_slope(f, r):
    """Differentiate the exact half-wave state x(1/2)=-x(0) in period T.
    At normalized phase q, x_T=exp(AqT)*x0_T+q*(Ax+b).
    The moving zero contributes no area since the rectified voltage vanishes there."""
    ind, cap, vg = 22e-6, 100e-9, 12.
    r = 1/(1/r+4/1e7)
    period = 1/f
    m = np.array([[-r/ind, -1/ind, vg/ind], [1/cap, 0., 0.], [0., 0., 0.]])
    half = expm(m*period/2)
    system = np.eye(2)+half[:2, :2]
    start = np.r_[np.linalg.solve(system, -half[:2, 2]), 1.]
    start_t = np.linalg.solve(system, -(m[:2, :2] @ (-start[:2])+m[:2, 2])/2)
    def voltage(q):
        return r*(expm(m*q*period) @ start)[0]
    zero = brentq(voltage, 0., .5, xtol=2e-15)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    total, slope = 0., 0.
    for left, right in ((0., zero), (zero, .5)):
        for node, w in zip(nodes, weights):
            q = (right+left+(right-left)*node)/2
            e = expm(m*q*period)
            state = e @ start
            xt = e[:2, :2] @ start_t + q*(m @ state)[:2]
            total += (right-left)*w*r*abs(state[0])
            slope -= (right-left)*w*r*np.sign(state[0])*xt[0]*period**2
    return total, slope


def test_series_resonant_control_reversal():
    """The exact DC frequency slope changes sign at the maximum of mean |v_R|.
    The square-wave and rectifier harmonics shift this maximum from the unloaded
    LC resonance. Check both slopes and locate the maximum without the engine."""
    fr, load = 1/(2*np.pi*np.sqrt(22e-6*100e-9)), 6.
    peak = brentq(lambda f: mean_and_slope(f, load)[1], .93*fr, 1.07*fr, xtol=1e-9)
    worst = 0.
    for f in (.83*fr, .96*fr, peak, 1.07*fr, 1.2*fr):
        ref, derivative = mean_and_slope(f, load)
        orbit, model = example(f, load=load, magnetizing=None)
        gain = model.transfer("frequency", "dc", 0.).real
        worst = finite_max(worst, abs(orbit.avg("Load.v")/ref-1), abs(gain-derivative)*fr/12)
        if f != peak:
            assert np.sign(gain) == np.sign(derivative)
    return worst, 1e-9, f"maximum at {peak:.5f} Hz, LC resonance {fr:.5f} Hz"


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
