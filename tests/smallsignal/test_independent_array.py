"""Independent peak-current legs and cache growth of simultaneous event analysis."""

from tests.support.numeric import finite_max
import sys
import time

from ._support import np, run
import pwlsim as P
from pwlx.smallsignal import Source, linearize


def legs(n):
    c = P.Circuit()
    c.V("V", "in", "0", 12.)
    c.V("Vo", "o", "0", 4.5)
    gates, guess = {}, {}
    period, duty = 8e-6, .375
    for j in range(n):
        a, h, f, l = (label+str(j) for label in ("a", "high", "free", "L"))
        c.L(l, a, "o", 16e-6)
        c.SW("H"+a, "in", a, 0., np.inf, h)
        c.SW("F"+a, a, "0", 0., np.inf, f)
        gates.update(P.pwm(period, .94, hi=h, lo=f))
        guess[l+".i"] = 5.-7.5/16e-6*duty*period
    sim = P.Simulator(c, period, gates, steps=32, tol_event=1e-19)
    for j in range(n):
        for prefix, value in (("high", 0), ("free", 1)):
            gate = prefix+str(j)
            sim.add_trigger(gate, "L"+str(j)+".i", gate, value, const=-5.)
    return sim.steady_state(x0=guess, n_init=0, nsamp=2)


def test_independent_phase_array():
    """Every leg has lambda=-D/(1-D). With fixed output clamp, a change of input
    voltage changes the trip by -D*T/(L*m1), giving a held map column
    -D^2*T/[L*(1-D)] in each independent winding."""
    worst = 0.
    for n in (1, 3, 8):
        orbit = legs(n)
        model = linearize(orbit, {"vin": Source("V")}, {"i": "L0.i"}).sampled()
        bg = -.375**2*8e-6/(16e-6*(1-.375))
        worst = finite_max(worst, np.max(abs(model.A+np.eye(n)*.6)), np.max(abs(model.B[:, 0]/bg-1)))
    return worst, 1e-9


def benchmark():
    """Minimum of three fresh simulator constructions, timing linearize alone."""
    for n in (1, 2, 4, 6):
        times = []
        for _ in range(3):
            orbit = legs(n)
            start = time.perf_counter()
            model = linearize(orbit, {"vin": Source("V")}, {"i": "L0.i"})
            times.append(time.perf_counter()-start)
            assert np.max(abs(model.sampled().A+np.eye(n)*.6)) < 1e-12
        stats = orbit.sim.cache_stats()
        print(f"{n} legs  {min(times):.6f} s  {stats['configs']} configurations  {stats['alg_mb']} MiB")


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    else:
        raise SystemExit(bool(run(globals())))
