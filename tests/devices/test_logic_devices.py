"""Devices on the core logic network (scr, triac, gto, relay, logic_comparator) against closed forms.

Each case runs four ways: the Python builder (add_device) and the netlist route (an X card expanded to the device's
A cards), each on the Python and the C++ backend.  References:
  - scr, R load: half-wave phase control, mean load voltage R / (R + ron) Vm (1 + cos a) / (2 pi) plus the
    off-state leakage terms of the blocking resistances (exact);
  - scr, R-L load: conduction from the firing angle a to the extinction angle b of
    i = Vm / Z (sin(t - phi) - sin(a - phi) e^(-(t - a) / tan phi)), mean output Vm (cos a - cos b) / (2 pi);
  - triac dimmer, R load: rms Vm / sqrt 2 sqrt(1 - a / pi + sin 2a / (2 pi));
  - gto: turned on at a and off at its turn-off gate at c < pi, mean Vm (cos a - cos c) / (2 pi);
  - relay: pick-up at i_pick on the coil's R-L charging curve, drop-out at i_drop on its decay, contacts after the
    transport delay (event instants);
  - logic_comparator: output bit instants on a ramp with hysteresis and propagation delay.
"""

from tests.support.numeric import finite_max
import math

import numpy as np
import pwlsim as P
from pwlsim import get_backend, set_backend

import pwlx.netlist as N
from pwlx.devices.library import add_device

BACKENDS = ("python", "cpp")
F, VM = 50.0, 100.0
W = 2 * math.pi * F
T = 1 / F


def _bit_changes(res, bit):
    out = []
    for ev in res.events:
        for name, old, new in ev["changes"]:
            if name == "gate:" + bit:
                out.append((ev["t"], new))
    return out


def _gate(*angles, width=1e-4):
    return [(a / W, a / W + width) for a in angles]


def _schedule(name, spans):
    return f".pwl_gates {name} " + " ".join(f"({a!r} {b!r})" for a, b in spans)


def _runs(build, gates, deck, period, analysis):
    """[(route, bit prefix, result)] for the two routes on both backends; analysis(sim) runs the solve"""
    out = []
    for be in BACKENDS:
        for route in ("python", "netlist"):
            previous_backend = get_backend()
            set_backend(be)
            try:
                if route == "python":
                    c = P.Circuit()
                    build(c)
                    sim = P.Simulator(c, period, gates, steps=400)
                    prefix = "{}."
                else:
                    sim = N.simulator(N.elaborate(N.parse(deck)), steps=400)
                    prefix = "{}:a."
                res = analysis(sim)
                st = sim.backend_stats()
                assert st["fallback"] == {} and st["python" if be == "cpp" else "cpp"] == 0, st
                out.append((route, prefix, res))
            finally:
                set_backend(previous_backend)
    return out


def _pss(sim):
    return sim.steady_state(tol=1e-10)


def test_scr_r_load():
    a, R, ron, roff = math.radians(60.), 10.0, 1e-3, 1e9

    def build(c):
        c.V("Vs", "s", "0", P.Sine(VM, F))
        add_device(c, "scr", "X1", "s", "o", "gp", vf=0.0, ron=ron, roff=roff, ilatch=1e-3)
        c.R("RL", "o", "0", R)

    deck = (f"Vs s 0 SIN(0 {VM} {F})\nX1 s o gp scr vf=0 ron={ron} roff={roff} ilatch=1m\nRL o 0 {R}\n"
            f".period {T!r}\n{_schedule('gp', _gate(a))}\n.steady")
    # leakage while blocking: forward before firing (series diode conducts, switch off: R + ron + roff), reverse
    # (diode and switch off: R + 2 roff)
    on = VM * (1 + math.cos(a)) / (R + ron)
    fwd = VM * (1 - math.cos(a)) / (R + ron + roff)
    rev = -2 * VM / (R + 2 * roff)
    ref = R * (on + fwd + rev) / (2 * math.pi)
    worst = 0.
    for route, prefix, res in _runs(build, {"gp": _gate(a)}, deck, T, _pss):
        worst = finite_max(worst, abs(res.avg("rl.v" if route == "netlist" else "RL.v") - ref) / ref)
        fire = [t for t, v in _bit_changes(res, prefix.format("x1" if route == "netlist" else "X1") + "q") if v == 1]
        assert len(fire) == 1 and abs(fire[0] - a / W) <= 1e-12 * T, (route, fire)
    return worst, 1e-9


def _extinction(a, phi, tanphi):
    def i(t):
        return math.sin(t - phi) - math.sin(a - phi) * math.exp(-(t - a) / tanphi)
    lo, hi = math.pi, 2 * math.pi
    assert i(lo) > 0 > i(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if i(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_scr_rl_load():
    a, R, L, roff = math.radians(45.), 10.0, 50e-3, 1e10
    phi = math.atan(W * L / R)
    b = _extinction(a, phi, W * L / R)

    def build(c):
        c.V("Vs", "s", "0", P.Sine(VM, F))
        add_device(c, "scr", "X1", "s", "o", "gp", vf=0.0, ron=0.0, roff=roff, ilatch=1e-3)
        c.R("RL", "o", "x", R)
        c.L("LL", "x", "0", L)

    deck = (f"Vs s 0 SIN(0 {VM} {F})\nX1 s o gp scr vf=0 ron=0 roff={roff} ilatch=1m\nRL o x {R}\nLL x 0 {L}\n"
            f".period {T!r}\n{_schedule('gp', _gate(a))}\n.steady")
    ref = VM * (math.cos(a) - math.cos(b)) / (2 * math.pi)
    worst = 0.
    for route, prefix, res in _runs(build, {"gp": _gate(a)}, deck, T, _pss):
        worst = finite_max(worst, abs(res.avg("v(o)") - ref) / ref)
        off = [t for t, v in _bit_changes(res, prefix.format("x1" if route == "netlist" else "X1") + "q") if v == 0]
        assert len(off) == 1 and abs(off[0] - b / W) <= 1e-7 * T, (route, off, b / W)
    return worst, 1e-8


def test_triac_dimmer():
    a, R, roff = math.radians(70.), 10.0, 1e10

    def build(c):
        c.V("Vs", "s", "0", P.Sine(VM, F))
        add_device(c, "triac", "X1", "s", "o", "gp", vf=0.0, ron=0.0, roff=roff, ilatch=1e-3)
        c.R("RL", "o", "0", R)

    spans = _gate(a, math.pi + a)
    deck = (f"Vs s 0 SIN(0 {VM} {F})\nX1 s o gp triac vf=0 ron=0 roff={roff} ilatch=1m\nRL o 0 {R}\n"
            f".period {T!r}\n{_schedule('gp', spans)}\n.steady")
    ref = VM / math.sqrt(2) * math.sqrt(1 - a / math.pi + math.sin(2 * a) / (2 * math.pi))
    worst = 0.
    for route, prefix, res in _runs(build, {"gp": spans}, deck, T, _pss):
        worst = finite_max(worst, abs(res.rms("rl.v" if route == "netlist" else "RL.v") - ref) / ref)
    return worst, 1e-8


def test_gto_turn_off():
    a, c_off, R, roff = math.radians(30.), math.radians(120.), 10.0, 1e10

    def build(c):
        c.V("Vs", "s", "0", P.Sine(VM, F))
        add_device(c, "gto", "X1", "s", "o", "gp", "go", vf=0.0, ron=0.0, roff=roff, ilatch=1e-3)
        c.R("RL", "o", "0", R)

    goff = [(c_off / W, c_off / W + 1e-4)]
    deck = (f"Vs s 0 SIN(0 {VM} {F})\nX1 s o gp go gto vf=0 ron=0 roff={roff} ilatch=1m\nRL o 0 {R}\n"
            f".period {T!r}\n{_schedule('gp', _gate(a))}\n{_schedule('go', goff)}\n.steady")
    ref = VM * (math.cos(a) - math.cos(c_off)) / (2 * math.pi)
    worst = 0.
    for route, prefix, res in _runs(build, dict(gp=_gate(a), go=goff), deck, T, _pss):
        worst = finite_max(worst, abs(res.avg("rl.v" if route == "netlist" else "RL.v") - ref) / ref)
    return worst, 1e-8


def test_relay_pick_drop():
    V, Rc, Lc, ipk, idr, delay, t1 = 10.0, 100.0, 1.0, 0.06, 0.02, 1e-3, 50e-3
    tau = Lc / Rc
    t_pick = tau * math.log(1 / (1 - ipk * Rc / V))
    i1 = V / Rc * (1 - math.exp(-t1 / tau))
    t_drop = t1 + tau * math.log(i1 / idr)

    def build(c):
        c.V("Vc", "c", "0", P.Pulse(0.0, V, width=t1))
        add_device(c, "relay", "K1", "c", "0", "com", "no", "nc", r_coil=Rc, l_coil=Lc, i_pick=ipk, i_drop=idr,
                   delay=delay, ron=1e-3, roff=1e9)
        c.V("Vb", "com", "0", 5.0)
        c.R("Rno", "no", "0", 10.0)
        c.R("Rnc", "nc", "0", 10.0)

    deck = (f"Vc c 0 PWL(0 {V} {t1!r} {V} {t1 * (1 + 1e-12)!r} 0)\n"
            f"XK1 c 0 com no nc relay r_coil={Rc} l_coil={Lc} i_pick={ipk} i_drop={idr} delay={delay} ron=1m "
            f"roff=1e9\nVb com 0 5\nRno no 0 10\nRnc nc 0 10")
    worst = 0.
    for route, prefix, res in _runs(build, {}, deck + "\n.tran 0.1", 0.1, lambda sim: sim.transient(0.1, nsamp=10)):
        nm = prefix.format("xk1" if route == "netlist" else "K1")
        ct = _bit_changes(res, nm + "ct")
        assert [v for _, v in ct] == [1, 0], (route, ct)
        worst = finite_max(worst, finite_max(abs(t - r) / 0.1 for (t, _), r in zip(ct, (t_pick + delay, t_drop + delay))))
        pick = _bit_changes(res, nm + "pick")
        worst = finite_max(worst, finite_max(abs(t - r) / 0.1 for (t, _), r in zip(pick, (t_pick, t_drop))))
    return worst, 1e-9


def test_logic_comparator_delay():
    slope, vt, vh, delay = 1e3, 1.0, 0.1, 1e-5

    def build(c):
        c.V("Vi", "i", "0", P.PWL([0.0, 2e-3, 4e-3], [0.0, 2.0, 0.0]))
        add_device(c, "logic_comparator", "U1", "i", "0", "out", "0", vol=0.0, voh=5.0, rout=10.0, vt=vt, vh=vh,
                   delay=delay)
        c.R("RL", "out", "0", 990.0)

    deck = (f"Vi i 0 PWL(0 0 2m 2 4m 0)\nXU1 i 0 out 0 logic_comparator vol=0 voh=5 rout=10 vt={vt} vh={vh} "
            f"delay={delay}\nRL out 0 990\n.tran 4m")
    up = (vt + vh) / slope + delay
    dn = 2e-3 + (2.0 - (vt - vh)) / slope + delay
    worst = 0.
    for route, prefix, res in _runs(build, {}, deck, 4e-3, lambda sim: sim.transient(4e-3, nsamp=40)):
        ch = _bit_changes(res, prefix.format("xu1" if route == "netlist" else "U1") + "cmp")
        assert [v for _, v in ch] == [1, 0], (route, ch)
        worst = finite_max(worst, finite_max(abs(t - r) / 4e-3 for (t, _), r in zip(ch, (up, dn))))
        ts, ys = res.samples("rl.v" if route == "netlist" else "RL.v")
        k = int(np.argmin(np.abs(ts - 2e-3)))
        worst = finite_max(worst, abs(ys[k] - 5.0 * 990.0 / 1000.0) / 5.0)
    return worst, 1e-9
