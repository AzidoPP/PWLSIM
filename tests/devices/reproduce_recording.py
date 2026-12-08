"""Four-element reproduction of settled-interval cancellation in Result.energy."""

from .checks import error
import numpy as np
import pwlsim as P


def run_example():
    v = np.array([0., 3., 4., 16., 40.])
    q = (np.interp(v, [0, 4, 16, 40], [0, 8, 18, 30])
         + np.interp(v, [0, 3, 40], [0, 1, 5])) * 1e-9
    c = P.Circuit()
    c.V("bus", "b", 0, 36)
    c.CQ("hi", "b", "x", list(zip(v, 1.3*q)), v0=36)
    c.CQ("lo", "x", 0, list(zip(v, .9*q)))
    c.R("on", "b", "x", 1.5)
    s = P.Simulator(c, 2e-6, steps=128, tol_event=1e-20)
    v_ref = [0, 3, 4, 16, 36]
    q_ref = np.interp(v_ref, v, q)
    exact = .4*np.trapz(v_ref, q_ref) + .9*36*q_ref[-1]
    for mode in ("default", "per step"):
        if mode == "per step":
            s.rec_steps_max = 1
        before = s.transient(.3e-6).energy("on")
        after = s.transient(1e-6).energy("on")
        print(f"{mode:8s}  E(1 us)-E(0.3 us)={after-before:.9g} J  "
              f"relative error at 1 us={error(after, exact):.9g}")


def linear_coordinates():
    """A single 6 nF branch in a switched divider, once in each storage coordinate."""
    for kind in ("C", "CQ"):
        c = P.Circuit()
        c.V("supply", "p", 0, 6.)
        c.R("load", "p", "d", 3.)
        c.SW("q", "d", 0, 1.5, float("inf"), "clk")
        if kind == "C":
            c.C("cap", "d", 0, 6e-9, v0=6.)
        else:
            c.CQ("cap", "d", 0, [(0.,0.),(1.,6e-9)], v0=6.)
        s = P.Simulator(c, 1e-6, {"clk":[(0.,.43e-6)]}, steps=90, tol_event=1e-21)
        r = s.steady_state(tol=1e-12, n_init=4, max_iter=20, nsamp=100)
        print(f"linear {kind:2s}  periodic relative work residual={r.balance()['rel']:.9g}")


if __name__ == "__main__":
    run_example()
    linear_coordinates()
