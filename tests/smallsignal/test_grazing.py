"""Threshold contact with a smooth interior peak that is absent from the firing log."""

from tests.support.numeric import finite_max
from ._support import np, run
from scipy.optimize import brentq
import pwlsim as P
from pwlx.smallsignal import Source, Threshold, floquet, linearize


def grazing_detector(offset=0., redundant=False, memory=True, orbit="stable"):
    period, duty = 1e-4, .7
    tau = np.array([.09, .32])*period
    on = np.exp(-duty*period/tau)
    off = np.exp(-(1-duty)*period/tau)
    initial = off*(1-on)/(1-on*off)
    ampl = 1-initial
    top = np.log(ampl[0]*tau[1]/(ampl[1]*tau[0]))/(1/tau[0]-1/tau[1])
    threshold = ampl[1]*np.exp(-top/tau[1])-ampl[0]*np.exp(-top/tau[0])
    c = P.Circuit()
    c.V("V", "g", "0", 1.)
    c.SW("Hi", "g", "s", 0., np.inf, "hi")
    c.SW("Lo", "0", "s", 0., np.inf, "lo")
    for name, value in zip(("Fast", "Slow"), tau):
        c.R("R"+name, "s", name, 100.)
        c.C(name, name, "0", value/100.)
    c.SW("Flag", "g", "out", 0., np.inf, "flag")
    c.R("Load", "out", "0", 10.)
    if memory:
        c.SW("MemoryDrive", "g", "m", 20., np.inf, "flag")
        c.R("Rm", "m", "0", 200.)
        c.C("Memory", "m", "0", 1e-6)
    gates = P.pwm(period, duty, hi="hi", lo="lo")
    gates["flag"] = 0 if redundant else [(0., .92*period)]
    sim = P.Simulator(c, period, gates, steps=80, tol_event=period*1e-14)
    sim.add_trigger("touch", "Fast.v - Slow.v", "flag", 0, const=-(threshold+offset))
    seed = {"Fast.v": initial[0], "Slow.v": initial[1]}
    if memory:
        pulse = 0. if redundant else .92*period
        if offset < 0 and not redundant:
            pulse = brentq(lambda t: ampl[1]*np.exp(-t/tau[1])-ampl[0]*np.exp(-t/tau[0])-threshold-offset,
                           0., top, xtol=1e-19)
        ea = np.exp(-pulse/(1e-6*(20*200/220)))
        eb = np.exp(-(period-pulse)/(200e-6))
        seed["Memory.v"] = (200/220)*eb*(1-ea)/(1-ea*eb)
    return sim.steady_state(x0=seed, n_init=0, origin=0, tol=1e-10, nsamp=128, orbit=orbit), top/period


def test_unfired_grazing_threshold():
    """A difference of charging exponentials has a known internal maximum. Lowering
    a latching threshold just below it cuts off a finite part of the pulse. Raising
    it leaves the fallback duty .92. A gate already off is insensitive to both.
    The threshold exactly at the maximum: the orbit lies on a border of the period map whose firing side jumps
    by a finite amount (one-sided derivative unbounded): orbit='any' returns it classified 'grazing' with that
    side singular and the other stable; the plain solve does not return it (UnstableOrbitError naming grazing)."""
    nominal, phase = grazing_detector(orbit="any")
    fl = nominal.info["floquet"]
    assert fl["stability"] == "grazing", fl
    assert sorted(s["singular"] for s in fl["sides"]) == [False, True], fl
    assert [s["stability"] for s in fl["sides"] if not s["singular"]] == ["stable"], fl
    try:
        grazing_detector()
    except P.UnstableOrbitError as err:
        assert "grazing" in str(err), err
    else:
        raise AssertionError("the plain solve returned the grazing orbit")
    low, _ = grazing_detector(-1e-6)
    high, _ = grazing_detector(1e-6)
    assert not any(("trigger", "touch") in e["triggered"] for e in nominal.events)
    assert abs(low.avg("Load.v")-phase) < .002 and abs(high.avg("Load.v")-.92) < 1e-12
    for analyse in (floquet, lambda r: linearize(r, {"r": Threshold("touch")}, {"v": "Load.v"})):
        try:
            analyse(nominal)
        except ValueError as err:
            assert "unfired threshold" in str(err), err
        else:
            raise AssertionError("the latch changes by a finite amount across the touched threshold")
    unused, _ = grazing_detector(redundant=True)
    h = linearize(unused, {"r": Threshold("touch")}, {"v": "Load.v"}).response(1300.)
    measured_only, _ = grazing_detector(memory=False)
    decay = np.exp(-1/np.array([.09, .32]))
    smooth = floquet(measured_only)
    flat = P.Circuit()
    flat.V("Fixed", "fixed", "0", 1.)
    flat.C("C", "a", "0", 1e-6)
    flat.R("R", "a", "0", 10.)
    flat.I("I", "0", "a", 0.)
    flat.SW("Extra", "a", "0", 2., np.inf, "latch")
    fsim = P.Simulator(flat, 1e-5, {"latch": 0})
    fsim.add_trigger("flat", "Fixed.v", "latch", 1, const=-1.)
    fr = fsim.steady_state(n_init=0)
    z = linearize(fr, {"i": Source("I")}, {"v": "C.v"}).response(1000.)[0, 0]
    flat_error = abs(z/(10/(1+2j*np.pi*1000e-5))-1)
    return finite_max(abs(h[0, 0]), flat_error, finite_max(abs(np.sort(smooth.transverse)-np.sort(decay)))), 1e-12, (
        f"one-sided pulse means {low.avg('Load.v'):.6g} and {high.avg('Load.v'):.6g} V")


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
