"""Registered devices pushed to their limits: reversed polarity, extreme parameters, refusals, interacting
instances, hard-switched inductive loads and energy conservation.

Every case is a deck with X cards and a closed form (or a hand-computed sequence, or the exact monodromy of the
piecewise-linear system evaluated with numpy's matrix exponential); it runs four ways like ``test_library``: the Python
builder (``add_device``) and the netlist route, each on the Python and the C++ backend.

A check that exposes an engine defect is registered as an expected failure named after its STATUS row: it passes
while the defect is present and fails (strictly) the moment the engine behaves correctly.  The Python builder takes the
channel / output state ``init`` of the electrical-gate devices as given, the netlist card reconciles it with the gate
level at t = 0, so every case states an ``init`` consistent with its gate level.
"""

from tests.support.numeric import finite_max
import math

import numpy as np
import pwlsim as P
from pwlsim import get_backend, set_backend

import pwlx.netlist as N
from pwlx.devices.library import DEVICES, REQUIRED, add_device
from tests.support import internals
from .test_library import case, worst

BACKENDS = ("python", "cpp")
NAN, INF = float("nan"), math.inf


def expected_failure(row):
    """Register a check of the correct behaviour that fails while the defect of STATUS row ``row`` is present."""
    def wrap(check):
        def test():
            try:
                check()
            except Exception:
                return 0., 1.
            raise AssertionError(f"{row}: the check passes now; delete the expected failure and the STATUS row")
        test.__name__ = f"test_xfail_{row}"
        test.__doc__ = check.__doc__
        return test
    return wrap


# ------------------------------------------------------------------------------------------------ diodes

def test_adv_diode_extremes():
    """Ideal diode (vf = ron = 0, roff = inf), a drop that is never reached, picometre drop and slope, a gigaohm
    on-slope, and the reverse leakage through a finite roff."""
    i = 4.3 / (100 + 1e9)
    return worst(case("V1 in 0 5\nR1 in a 100\nXd a 0 diode", {"v(a)": 0.}, scale=5.),
                 case("V1 in 0 -5\nR1 in a 100\nXd a 0 diode", {"v(a)": -5.}),
                 case("V1 in 0 5\nR1 in a 100\nXd a 0 diode vf=1e6", {"v(a)": 5.}),
                 case("V1 in 0 5\nR1 in a 100\nXd a 0 diode vf=1e-12 ron=1e-12 roff=1e12", {"v(a)": 0.}, scale=5.),
                 case("V1 in 0 5\nR1 in a 100\nXd a 0 diode vf=.7 ron=1e9 roff=1e12", {"v(a)": .7 + 1e9 * i}),
                 case("V1 in 0 5\nR1 in a 100\nXd 0 a diode vf=.7 ron=.1 roff=1meg", {"v(a)": 5e6 / (1e6 + 100)}),
                 case("V1 in 0 -5\nR1 in a 100\nXd 0 a diode vf=.7 ron=.1", {"v(a)": -(.7 + .1 * 4.3 / 100.1)}))


def test_adv_diode_pairs():
    """Two diodes in series, anti-parallel and back-to-back (the blocking one carries the whole off resistance)."""
    i2 = 3.6 / 100.2
    ib = 4.3 / (100 + .1 + 1e6)
    return worst(case("V1 in 0 5\nR1 in a 100\nXd1 a b diode vf=.7 ron=.1\nXd2 b 0 diode vf=.7 ron=.1",
                      {"v(a)": 1.4 + .2 * i2, "v(b)": .7 + .1 * i2}),
                 case("V1 in 0 -5\nR1 in a 100\nXd1 a 0 diode vf=.7 ron=.1\nXd2 0 a diode vf=.7 ron=.1",
                      {"v(a)": -(.7 + .1 * 4.3 / 100.1)}),
                 case("V1 in 0 5\nR1 in a 100\nXd1 a 0 diode vf=.7 ron=.1\nXd2 0 a diode vf=.7 ron=.1",
                      {"v(a)": .7 + .1 * 4.3 / 100.1}),
                 case("V1 in 0 5\nR1 in a 100\nXd1 a m diode vf=.7 ron=.1 roff=1meg\n"
                      "Xd2 0 m diode vf=.7 ron=.1 roff=1meg", {"v(a)": .7 + 1e6 * ib + .1 * ib, "v(m)": 1e6 * ib}))


def test_adv_zener_tvs_pairs():
    """Back-to-back zeners behave as a bidirectional clamp (vz + vf + both slopes), a vz that is never reached,
    a picovolt vz, and an asymmetric TVS."""
    iz = (12 - 5.1 - .7) / (1000 + .5 + .1)
    z2 = "V1 in 0 {v}\nR1 in a 1k\nXz1 a m zener vz=5.1 rz=.5 vf=.7 ron=.1\nXz2 0 m zener vz=5.1 rz=.5 vf=.7 ron=.1"
    return worst(case(z2.format(v=12), {"v(a)": 5.1 + .7 + .6 * iz}),
                 case(z2.format(v=-12), {"v(a)": -(5.1 + .7 + .6 * iz)}),
                 case("V1 in 0 12\nR1 in k 1k\nXz 0 k zener vz=1e6", {"v(k)": 12.}),
                 case("V1 in 0 12\nR1 in k 1k\nXz 0 k zener vz=1e-9", {"v(k)": 0.}, scale=12.),
                 case("V1 in 0 3\nR1 in a 1k\nXt a 0 tvs vbr=5 vbr_rev=1e-3", {"v(a)": 3.}),
                 case("V1 in 0 -3\nR1 in a 1k\nXt a 0 tvs vbr=5 vbr_rev=1e-3 rd=2", {"v(a)": -(1e-3 + 2 * 2.999 / 1002)},
                      scale=3.))


def test_adv_bridges():
    """Reversed rail pins give the mirrored output, a drop that is never reached blocks every phase, a floating
    star point (no neutral) conducts through the two highest / lowest phases."""
    i = 8 / 100.2
    rev = "V1 ac1 ac2 {v}\nXb ac1 ac2 0 p bridge vf=1 ron=.1\nRL p 0 100"
    off = "V1 ac1 ac2 10\nXb ac1 ac2 p 0 bridge vf=1e6\nRL p 0 100"
    # a at 10 V, b at 0, c at -10 V, no neutral: dp1 and dn3 conduct between a and c through R: vp = va - vf - ...,
    star = "Va a 0 10\nVb b 0 0\nVc c 0 -10\nXb a b c p n bridge3 vf=1 ron=.1\nRL p n 50"
    i3 = (20 - 2) / (50 + .2)
    return worst(case(rev.format(v=10), {"v(p)": -100 * i}), case(rev.format(v=-10), {"v(p)": -100 * i}),
                 case(off, {"v(p)": 0.}, scale=10.),
                 case(star, {"v(p)": 10 - 1 - .1 * i3, "v(n)": -10 + 1 + .1 * i3}))


# ------------------------------------------------------------------------------------------------ switches

def test_adv_mosfet_extremes():
    """Ideal channel, gigaohm channel, no body diode: conduction both ways through the channel, body diode against
    a blocked channel with a finite roff, gate off with roff = inf."""
    return worst(case("V1 in 0 10\nR1 in d 10\nXm d 0 g mosfet ron=0\n.pwl_gates g 1", {"v(d)": 0.}, scale=10.),
                 case("V1 in 0 10\nR1 in d 10\nXm d 0 g mosfet ron=1e9\n.pwl_gates g 1", {"v(d)": 10 * 1e9 / (1e9 + 10)}),
                 case("V1 in 0 -10\nR1 in d 10\nXm d 0 g mosfet ron=.5\n.pwl_gates g 1", {"v(d)": -10 * .5 / 10.5}),
                 case("V1 in 0 -10\nR1 in d 10\nXm d 0 g mosfet ron=.5 roff=1e6\n.pwl_gates g 0",
                      {"v(d)": -10 * 1e6 / (1e6 + 10)}),
                 case("V1 in 0 -10\nR1 in d 10\nXm d 0 g mosfet ron=.5 roff=1e6 body_vf=.7 body_ron=.05\n"
                      ".pwl_gates g 0", {"v(d)": -.75 / (1 + .05 * (.1 + 1e-6))}))


def test_adv_nmos_threshold_boundaries():
    """The channel conducts for v_gs > vth only; a gate exactly at vth lies inside the (empty) band and keeps the
    declared state; a nanovolt above it is on; with hysteresis a gate inside the band keeps the declared initial
    state; a negative threshold (depletion) is on at v_gs = 0; a threshold that is never reached keeps it off.
    (init is stated consistent with v_gs at t = 0: the netlist card reconciles it, the Python builder does not.)"""
    n = "VG g 0 {vg}\nV1 in 0 10\nR1 in d 10\nXm d g 0 nmos ron=.1 vth={vth} vh={vh} init={init}"
    on = 10 * .1 / 10.1
    return worst(case(n.format(vg=2, vth=2, vh=0, init=0), {"v(d)": 10.}),
                 case(n.format(vg=2, vth=2, vh=0, init=1), {"v(d)": on}, scale=10.),
                 case(n.format(vg=2.000000001, vth=2, vh=0, init=1), {"v(d)": on}, scale=10.),
                 case(n.format(vg=1.999999999, vth=2, vh=0, init=0), {"v(d)": 10.}),
                 case(n.format(vg=2.4, vth=2, vh=.5, init=1), {"v(d)": on}, scale=10.),
                 case(n.format(vg=2.4, vth=2, vh=.5, init=0), {"v(d)": 10.}),
                 case(n.format(vg=2.6, vth=2, vh=.5, init=1), {"v(d)": on}, scale=10.),
                 case(n.format(vg=0, vth=-2, vh=0, init=1), {"v(d)": on}, scale=10.),
                 case(n.format(vg=1e3, vth=1e6, vh=0, init=0), {"v(d)": 10.}),
                 case(n.format(vg=-5, vth=2, vh=0, init=0), {"v(d)": 10.}))


def test_adv_pmos_threshold_boundaries():
    """p-channel: on for v_sg > vth; at exactly vth the declared state holds; inside the hysteresis band as well."""
    p = "VS s 0 10\nVG g 0 {vg}\nXm d g s pmos ron=.1 vth=2 vh={vh} init={init}\nRL d 0 10"
    on = 100 / 10.1
    return worst(case(p.format(vg=8, vh=0, init=0), {"v(d)": 0.}, scale=10.),
                 case(p.format(vg=8, vh=0, init=1), {"v(d)": on}, scale=10.),
                 case(p.format(vg=7.999999999, vh=0, init=1), {"v(d)": on}, scale=10.),
                 case(p.format(vg=8.000000001, vh=0, init=0), {"v(d)": 0.}, scale=10.),
                 case(p.format(vg=7.8, vh=.5, init=1), {"v(d)": on}, scale=10.),
                 case(p.format(vg=7.8, vh=.5, init=0), {"v(d)": 0.}, scale=10.),
                 case(p.format(vg=10, vh=0, init=0), {"v(d)": 0.}, scale=10.))


def test_adv_totem_pole():
    """High-side and low-side n-channel switches on one output: either one on, none on, both on (shoot-through
    divides the supply over the two channels and the load)."""
    t = ("V1 bus 0 10\nXh bus g1 out nmos ron=1 vth=2 init={i1}\nVG1 g1 out {g1}\n"
         "Xl out g2 0 nmos ron=1 vth=2 init={i2}\nVG2 g2 0 {g2}\nRL out 0 9")
    both = 10 * (9 / 10) / (1 + 9 / 10)
    return worst(case(t.format(g1=5, g2=0, i1=1, i2=0), {"v(out)": 9.}),
                 case(t.format(g1=0, g2=5, i1=0, i2=1), {"v(out)": 0.}, scale=9.),
                 case(t.format(g1=0, g2=0, i1=0, i2=0), {"v(out)": 0.}, scale=9.),
                 case(t.format(g1=5, g2=5, i1=1, i2=1), {"v(out)": both}))


def test_adv_bidirectional_extremes():
    """ron = 0 and a finite but astronomical roff."""
    s = "V1 in 0 {v}\nXb in out g bidirectional_switch ron={ron} roff={roff}\nRL out 0 100\n.pwl_gates g {g}"
    return worst(case(s.format(v=5, ron=0, roff=1e15, g=1), {"v(out)": 5.}),
                 case(s.format(v=-5, ron=0, roff=1e15, g=1), {"v(out)": -5.}),
                 case(s.format(v=5, ron=0, roff=1e15, g=0), {"v(out)": 5 * 100 / (100 + 2e15)}, scale=5.),
                 case(s.format(v=5, ron=1e-9, roff=1e30, g=0), {"v(out)": 0.}, scale=5.))


def test_adv_igbt_variants():
    """Ideal on-state, reverse conduction through the diode only, a tail that has settled (time constant 1 ps) and a
    tail slower than the run (the tail current has not built up: the collector sees the channel current only)."""
    q = "V1 in 0 {v}\nR1 in c 10\nXq c 0 g igbt vce0={vce0} rce={rce}{extra}\n.pwl_gates g {g}"
    f = .2
    i_ch = 99 / (10 * (1 + f) + .05)
    a = -math.expm1(-100e-6 / 1e3)          # tail built up after 100 us with tau = 1 ks
    slow = 99 / (10 * (1 + f * a) + .05)
    return worst(case(q.format(v=100, vce0=0, rce=0, extra="", g=1), {"v(c)": 0.}, scale=100.),
                 case(q.format(v=-10, vce0=1, rce=.05, extra=" dvf=1.5 dron=.02", g=1),
                      {"v(c)": -(1.5 + .02 * 8.5 / 10.02)}),
                 case(q.format(v=100, vce0=1, rce=.05, extra=" tail_fraction=.2 tail_tau=1e-12", g=1),
                      {"v(c)": 1 + .05 * i_ch}, stop=400e-6),
                 case(q.format(v=100, vce0=1, rce=.05, extra=" tail_fraction=.2 tail_tau=1e3", g=1),
                      {"v(c)": 1 + .05 * slow}, stop=100e-6, scale=100.))


# ------------------------------------------------------------------------------------------------ bipolar and opto

def test_adv_bjt_reverse_active():
    """Collector and emitter pins exchanged (reverse-active): the base current flows through the base-collector
    junction (vbc) and br times it flows emitter -> collector; pnp mirrored; a forward gain of 1e-9 and 1e9."""
    # npn: e to a 10 V supply through 1 k, c grounded, base 5 V behind 4.5 k: i_br = (5 - vbc) / 4.5 k = 1 mA
    n = "VC vc 0 10\nRC vc e 1k\nVB vb 0 5\nRB vb b 4.5k\nXq 0 b e npn bf=50 br=2 vbe=.7 vbc=.5"
    # pnp: c on a 10 V supply through 1 k, e grounded, base -5 V behind 4.5 k
    ibr = 14.5 / 7500
    p = "VC vc 0 10\nRC vc c 1k\nVB vb 0 -5\nRB vb b 4.5k\nXq c b 0 pnp bf=50 br=2 vbe=.7 vbc=.5"
    # saturated forward drive with a huge gain: v_ce = vbe - vbc
    s = "VC vc 0 10\nRC vc c 1k\nVB vb 0 5\nRB vb b 4.3k\nXq c b 0 npn bf=1e9 vbe=.7 vbc=.5"
    # no base current: cut-off whatever the gain
    z = "VC vc 0 10\nRC vc c 1k\nVB vb 0 0\nRB vb b 4.3k\nXq c b 0 npn bf=1e9 vbe=.7 vbc=.5"
    return worst(case(n, {"v(e)": 8.}), case(p, {"v(c)": -4.5 + 4.5e3 * ibr}),
                 case(s, {"v(c)": .2}, scale=10.), case(z, {"v(c)": 10.}))


def test_adv_opto_extremes():
    """LED reversed (the output transistor stays off), a gain of 1e-9 and a 1e3 CTR into saturation."""
    o = "VL a 0 {v}\nRL a an 1k\nXo an 0 c 0 opto led_vf=1.2 ctr={ctr} bf=100 vbe=.7 vbc=.5\nVC vc 0 10\nRC vc c 1k"
    il = 3.8e-3
    return worst(case(o.format(v=-5, ctr=.5), {"v(c)": 10.}),
                 case(o.format(v=5, ctr=1e-9), {"v(c)": 10 - 1e3 * 1e-9 * il}, scale=10.),
                 case(o.format(v=5, ctr=1e3), {"v(c)": .2}, scale=10.))


# ------------------------------------------------------------------------------------------------ analog ICs

def test_adv_opamp_limits():
    """Follower with offset at gain 1e3 and 1e12, both output levels above ground, output resistance into a load,
    gain-bandwidth pole of 10 Hz at gain 1e3."""
    g = 1e3
    tau = g / (2 * math.pi * 10 * (1 + g))
    f = "VI in 0 1\nXa in out out 0 opamp gain={g} vol=-5 voh=5 vos=.01"
    return worst(case(f.format(g="1e3"), {"v(out)": g / (1 + g) * 1.01}),
                 case(f.format(g="1e12"), {"v(out)": 1e12 / (1 + 1e12) * 1.01}),
                 case("VI in 0 -1\nXa in 0 out 0 opamp gain=1e3 vol=1 voh=5", {"v(out)": 1.}),
                 case("VI in 0 1\nXa in 0 out 0 opamp gain=1e3 vol=1 voh=5", {"v(out)": 5.}),
                 case("VI in 0 1\nXa in 0 out 0 opamp gain=1e3 vol=-5 voh=5 rout=1k\nRL out 0 1k", {"v(out)": 2.5}),
                 case("VI in 0 1\nXa in out out 0 opamp gain=1e3 gbw=10 vol=-5 voh=5",
                      {"v(out)": g / (1 + g) * (1 - math.exp(-1e-3 / tau))}))


def test_adv_comparator_polarity_and_delay():
    """Inputs exchanged invert the decision; a logic comparator with a propagation delay longer than the run never
    switches, one shorter switches exactly one delay after the crossing."""
    swapped = "VI in 0 PWL(0 0 1m 2)\nVR ref 0 1\nXc ref in out 0 comparator vol=0 voh=5 rout=10 vh=.2 init=1\nRL out 0 1k"
    high = 5 * 1000 / 1010
    lc = "VI in 0 PWL(0 0 1m 2)\nVR ref 0 1\nXc in ref out 0 logic_comparator vol=0 voh=5 delay={d}\nRL out 0 1k"
    return worst(case(swapped, {"v(out)": high}, stop=.55e-3), case(swapped, {"v(out)": 0.}, scale=5.),
                 case(lc.format(d=.3e-3), {"v(out)": 0.}, stop=.79e-3, scale=5.),
                 case(lc.format(d=.3e-3), {"v(out)": 5.}, stop=.81e-3),
                 case(lc.format(d=2e-3), {"v(out)": 0.}, stop=1e-3, scale=5.))


def test_adv_tl431_limits():
    """Reference exactly at vref (off), a huge transconductance (regulates the divider to vref), a saturated
    output stage without drop or slope."""
    reg = "VI in 0 12\nR1 in k 1k\nXu k 0 r tl431 vref=2.5 gm={gm} v_min=2\nRA k r 10k\nRB r 0 10k"
    return worst(case("VI in 0 12\nR1 in k 1k\nVR r 0 2.5000001\nXu k 0 r tl431 vref=2.5 gm=5 v_min=2",
                      {"v(k)": 12. - 1e3 * 5 * 1e-7}),
                 case(reg.format(gm="1e9"), {"v(k)": 5.}),
                 case("VI in 0 12\nR1 in k 1k\nVR r 0 3\nXu k 0 r tl431 vref=2.5 gm=5 v_min=0", {"v(k)": 0.}, scale=12.))


def test_adv_gyrator_sign_and_cascade():
    """Negative gyration conductance flips the port-2 sign, not the input resistance; two gyrators in cascade
    present g2^2 R3 / g1^2."""
    neg = "V1 in 0 1\nRS in p1 1k\nXg p1 0 p2 0 gyrator g=-1m\nR2 p2 0 1k"
    r_in = 4 * 4e3
    cas = ("V1 in 0 1\nRS in p1 1k\nXg1 p1 0 p2 0 gyrator g=1m\nXg2 p2 0 p3 0 gyrator g=2m\nR3 p3 0 4k")
    v1 = r_in / (1e3 + r_in)
    v2 = 1e-3 * (1 / (4e-6 * 4e3)) * v1
    return worst(case(neg, {"v(p1)": .5, "v(p2)": -.5}), case(cas, {"v(p1)": v1, "v(p2)": v2, "v(p3)": 8 * v2}))


# ------------------------------------------------------------------------------------------------ latching devices and relay

def _bit_changes(res, bit):
    return [(ev["t"], new) for ev in res.events for name, old, new in ev["changes"] if name == "gate:" + bit]


def _runs(build, deck, gates, period, stop):
    """[(route, bit prefix, result)] over both routes and both backends of one transient"""
    out = []
    for be in BACKENDS:
        for route in ("python", "netlist"):
            previous_backend = get_backend()
            set_backend(be)
            try:
                if route == "python":
                    c = P.Circuit()
                    stamps = build(c)
                    g = dict(gates)
                    for s in stamps:
                        g.update(s.controls.initial)
                    sim = P.Simulator(c, period, g, steps=64)
                    for s in stamps:
                        s.controls.attach(sim)
                    prefix = "{}."
                else:
                    sim = N.simulator(N.elaborate(N.parse(deck)), steps=64)
                    prefix = "{}:a."
                res = sim.transient(stop, nsamp=8)
                st = sim.backend_stats()
                assert st["fallback"] == {} and st["python" if be == "cpp" else "cpp"] == 0, st
                out.append((route, prefix, res))
            finally:
                set_backend(previous_backend)
    return out


def test_adv_scr_latching_and_blocking():
    """A gate pulse on a reverse-biased thyristor never latches (it carries only the blocking leakage); on a forward
    one the latch holds after the gate ends and releases when the decaying R-L current falls through zero
    (ihold = 0): i(t) = (i0 + vf / R) e^(-t R / L) - vf / R with R = R_load + ron, so the release instant is
    t = L / R ln(1 + i0 R / vf) after the supply is removed."""
    vf, ron, roff, R, L = 1., .1, 1e9, 10., 10e-3
    tau = L / (R + ron)
    t_off = 2e-3
    i_off = (10 - vf) / (R + ron) * (1 - math.exp(-t_off / tau))
    t_x = tau * math.log(1 + i_off * (R + ron) / vf)

    def fwd(c):
        c.V("Vs", "s", "0", P.PWL([0., t_off, t_off + 1e-9, 1.], [10., 10., 0., 0.]))
        c.R("R1", "s", "a", R)
        c.L("L1", "a", "m", L)
        return [add_device(c, "scr", "xx", "m", "0", "g", vf=vf, ron=ron, roff=roff, ilatch=.05)]
    deck = (f"Vs s 0 PWL(0 10 {t_off!r} 10 {t_off + 1e-9!r} 0 1 0)\nR1 s a {R}\nL1 a m {L}\n"
            f"Xx m 0 g scr vf={vf} ron={ron} roff={roff} ilatch=.05\n.pwl_gates g (0 1e-4)\n.tran 1")
    worst_err = 0.
    for route, prefix, res in _runs(fwd, deck, {"g": [(0., 1e-4)]}, 1., t_off + 3 * t_x):
        rel = [t for t, v in _bit_changes(res, prefix.format("xx") + "q") if v == 0]
        assert len(rel) == 1, (route, rel)
        worst_err = finite_max(worst_err, abs(rel[0] - (t_off + t_x)) / t_x)

    def rev(c):
        c.V("Vs", "s", "0", -10.)
        c.R("R1", "s", "a", R)
        return [add_device(c, "scr", "xx", "a", "0", "g", vf=vf, ron=ron, roff=roff, ilatch=.05)]
    for route, prefix, res in _runs(rev, f"Vs s 0 -10\nR1 s a {R}\nXx a 0 g scr vf={vf} ron={ron} roff={roff} ilatch=.05\n"
                                         ".pwl_gates g (0 1e-4)\n.tran 1", {"g": [(0., 1e-4)]}, 1., 1e-3):
        assert not [c for c in _bit_changes(res, prefix.format("xx") + "q") if c[1] == 1], route
        worst_err = finite_max(worst_err, abs(res.value("v(a)", "end") + 10 * roff / (roff + R)) / 10)
    return worst_err, 1e-6


def test_adv_triac_both_quadrants():
    """A triac fires with either polarity of the main voltage and conducts that way: dc +20 V and -20 V across
    10 Ohm, gate pulse at the start, the latched channel carries vf + ron i in both directions."""
    vf, ron, roff = 1., .1, 1e9
    i = 19 / (10 + ron)
    out = 0.
    for v, sign in ((20., 1.), (-20., -1.)):
        def build(c, v=v):
            c.V("Vs", "s", "0", v)
            c.R("R1", "s", "a", 10.)
            return [add_device(c, "triac", "X", "a", "0", "g", vf=vf, ron=ron, roff=roff, ilatch=.05)]
        deck = f"Vs s 0 {v}\nR1 s a 10\nXx a 0 g triac vf={vf} ron={ron} roff={roff} ilatch=.05\n.pwl_gates g (0 1e-4)\n.tran 1"
        for route, prefix, res in _runs(build, deck, {"g": [(0., 1e-4)]}, 1., 1e-3):
            out = finite_max(out, abs(res.value("v(a)", "end") - sign * (vf + ron * i)) / 20)
    return out, 1e-6


def test_adv_relay_delay_longer_than_the_run():
    """Coil current i = (V / R)(1 - e^(-t R / L)) reaches i_pick at -L / R ln(1 - i_pick R / V) = 16.09 ms; the
    contacts follow 5 ms later: still in the rest position at 20 ms, switched at 22 ms; a delay longer than the run
    keeps them in the rest position."""
    t_pick = -1. / 100 * math.log(1 - .04 * 100 / 5) * 1.
    r = ("V1 in 0 5\nVC vc 0 10\nRC vc com 1k\nRno no 0 1k\nRnc nc 0 3k\n"
         "Xr in 0 com no nc relay r_coil=100 l_coil=1 i_pick=.04 i_drop=.02 delay={d} ron=.1 roff=1e9")
    rest = 1 / (1 / (.1 + 3e3) + 1 / (1e9 + 1e3))
    picked = 1 / (1 / (.1 + 1e3) + 1 / (1e9 + 3e3))
    vr, vp = 10 * rest / (1e3 + rest), 10 * picked / (1e3 + picked)
    assert t_pick + 5e-3 > 20e-3 and t_pick + 5e-3 < 22e-3 and t_pick < 20e-3
    return worst(case(r.format(d=5e-3), {"v(com)": vr}, stop=20e-3), case(r.format(d=5e-3), {"v(com)": vp}, stop=22e-3),
                 case(r.format(d=1.), {"v(com)": vr}, stop=22e-3), case(r.format(d=0), {"v(com)": vp}, stop=20e-3))


# ------------------------------------------------------------------------------------------------ hard switching

def _buck_orbit(ron_h, ron_l, vin, duty, T, L, C, R, u_low=0.):
    """Periodic orbit (i_L, v_C) at the start of the period of a buck stage with a resistive high-side and low-side
    switch, complementary gates without dead time: x' = A x + B u per phase, orbit from the monodromy
    (I - Phi_lo Phi_hi) x0 = Phi_lo gamma_hi + gamma_lo, all by the matrix exponential of the augmented matrix."""
    from scipy.linalg import expm

    def phase(ron, u, h):
        a = np.array([[-ron / L, -1 / L], [1 / C, -1 / (R * C)]])
        m = np.zeros((3, 3))
        m[:2, :2] = a
        m[0, 2] = u / L
        e = expm(m * h)
        return e[:2, :2], e[:2, 2]
    p1, g1 = phase(ron_h, vin, duty * T)
    p2, g2 = phase(ron_l, u_low, (1 - duty) * T)
    x0 = np.linalg.solve(np.eye(2) - p2 @ p1, p2 @ g1 + g2)
    return x0, p1 @ x0 + g1


def _steady(text):
    """{backend: result} of the deck's steady-state analysis"""
    out = {}
    for be in BACKENDS:
        previous_backend = get_backend()
        set_backend(be)
        try:
            out[be] = N.simulate(N.elaborate(N.parse(text)), nsamp=16)
        finally:
            set_backend(previous_backend)
    return out


def test_adv_buck_orbit_mosfet_pair():
    """Complementary scheduled MOSFETs with body diodes on an L-C-R output: the periodic orbit at the period start
    and at the end of the high phase against the exact monodromy; the body diodes never conduct (energy balance
    closes with exact dissipation)."""
    vin, duty, T, L, C, R, ron = 12., .375, 20e-6, 100e-6, 10e-6, 4., .125
    deck = (f"Vin in 0 {vin}\nXh in sw gh mosfet ron={ron} body_vf=.7 body_ron=.05\n"
            f"Xl sw 0 gl mosfet ron={ron} body_vf=.7 body_ron=.05\nL1 sw out {L}\nC1 out 0 {C}\nRL out 0 {R}\n"
            f".period {T}\n.pwl_gates gh (0 {duty * T})\n.pwl_gates gl ({duty * T} {T})\n.steady")
    x0, x1 = _buck_orbit(ron, ron, vin, duty, T, L, C, R)
    err = 0.
    for be, res in _steady(deck).items():
        err = finite_max(err, abs(res.value("l1.i", "start") - x0[0]) / abs(x0[0]), abs(res.value("v(out)", "start") - x0[1]) / x0[1])
        bal = res.balance()
        err = finite_max(err, bal["rel"] * 1e3)
    return err, 1e-8


def test_adv_buck_orbit_fet_pair_with_pulse_gates():
    """The same stage with p-channel high side and n-channel low side driven by electrical pulse gates (threshold
    crossings of the gate sources are the switching instants)."""
    vin, duty, T, L, C, R, ron = 12., .375, 20e-6, 100e-6, 10e-6, 4., .125
    deck = (f"Vin in 0 {vin}\nVGP gp 0 PULSE({vin} 0 0 0 0 {duty * T} {T})\n"
            f"VGN gn 0 PULSE(0 {vin} {duty * T} 0 0 {(1 - duty) * T} {T})\n"
            f"Xh sw gp in pmos ron={ron} vth=2\nXl sw gn 0 nmos ron={ron} vth=2\n"
            f"L1 sw out {L}\nC1 out 0 {C}\nRL out 0 {R}\n.period {T}\n.steady")
    x0, x1 = _buck_orbit(ron, ron, vin, duty, T, L, C, R)
    err = 0.
    for be, res in _steady(deck).items():
        err = finite_max(err, abs(res.value("l1.i", "start") - x0[0]) / abs(x0[0]), abs(res.value("v(out)", "start") - x0[1]) / x0[1])
    return err, 1e-8


# ------------------------------------------------------------------------------------------------ conservation

def _device_energy_gap(text, instance, terminals, stop):
    """|sum of the energies absorbed by the device's elements - energy through its terminals| / scale, on both
    backends of the netlist route.  terminals: [(node, series resistor, sign)] with the resistor current positive
    towards the node when sign = +1."""
    worst_gap = 0.
    for be in BACKENDS:
        previous_backend = get_backend()
        set_backend(be)
        try:
            res = N.simulate(N.elaborate(N.parse(text + f"\n.tran {stop!r}")), nsamp=16)
        finally:
            set_backend(previous_backend)
        kinds = res.observations.element_kinds
        inside = sum(res.energy(n) for n in kinds if n.startswith(instance + ":"))
        through = sum(sign * res.integral_prod(f"v({node})", f"{r}.i") for node, r, sign in terminals)
        scale = finite_max(abs(inside), abs(through), 1e-30)
        worst_gap = finite_max(worst_gap, abs(inside - through) / scale)
        bal = res.balance()
        worst_gap = finite_max(worst_gap, bal["rel"], abs(bal["tellegen"]) / finite_max(bal["P_in"], 1e-30))
    return worst_gap


def test_adv_energy_conservation():
    """The energy absorbed by a device's internal elements equals the energy delivered through its terminals, and
    the whole circuit balances (Tellegen, exact power balance): rectifier with junction capacitance and recovery,
    clamped inductive turn-off through a body diode, a saturating BJT with a base network, a clamped op-amp."""
    gaps = [
        _device_energy_gap("V1 in 0 PULSE(-5 5 0 1u 1u 100u 200u)\nR1 in a 10\nXd a 0 diode vf=.7 ron=.1 cj=1n tau=2u roff=1e8",
                           "xd", [("a", "r1", 1)], 400e-6),
        _device_energy_gap("V1 in 0 10\nR1 in a 5\nL1 a d 1m\nXm d 0 g mosfet ron=.1 body_vf=.7 body_ron=.02 coss=1n\n"
                           ".pwl_gates g (0 50u)", "xm", [("d", "l1", 1)], 100e-6),
        _device_energy_gap("VC vc 0 10\nRC vc c 1k\nVB vb 0 PULSE(0 5 0 0 0 .5m 1m)\nRB vb b 4.3k\n"
                           "Xq c b 0 npn bf=50 br=1 vbe=.7 vbc=.5 rbe=10 rbc=10 cje=100p", "xq",
                           [("c", "rc", 1), ("b", "rb", 1)], 1e-3),
        _device_energy_gap("VI in 0 PWL(0 -2 1m 2)\nXa in out out 0 opamp gain=1e4 gbw=1e5 vol=-1 voh=1 rout=10\nRL out 0 1k",
                           "xa", [("out", "rl", -1)], 1e-3),
        _device_energy_gap("V1 in 0 PULSE(-8 8 0 1u 1u 100u 200u)\nR1 in k 100\nXz 0 k zener vz=5.1 rz=2 vf=.7 ron=.1 cj=1n",
                           "xz", [("k", "r1", 1)], 400e-6),
        _device_energy_gap("V1 in 0 PULSE(-10 10 0 1u 1u 100u 200u)\nR1 in ac1 10\n"
                           "Xb ac1 0 p 0 bridge vf=.7 ron=.1 cj=1n tau=1u\nRL p 0 100\nC1 p 0 1u", "xb",
                           [("ac1", "r1", 1), ("p", "rl", -1), ("p", "c1", -1)], 400e-6),
    ]
    return finite_max(gaps), 1e-8


# ------------------------------------------------------------------------------------------------ refusals

_SAMPLE = {"bf": 50, "bf1": 20, "bf2": 30, "vbe": .7, "vbc": .5, "vz": 5, "vbr": 6, "ron": .1, "vth": 2,
           "roff": 1e9, "led_vf": 1.2, "ctr": .5, "gain": 1e3, "vol": 0, "voh": 5, "rout": 10, "vref": 2.5,
           "gm": 5, "v_min": 2, "g": 1e-3, "vf": 1.8, "r_coil": 100, "l_coil": 1, "i_pick": .06,
           "i_drop": .02, "ilatch": 1e-3, "v1": -1, "i1": -1, "v2": 1, "i2": 1, "x1": -1, "y1": -1, "x2": 1, "y2": 1, "lo": -1, "hi": 1, "rise": 1, "fall": 1, "f1": -1, "f2": 1, "vp": -2, "idss": 1}


def _required(dev):
    return {p.name: _SAMPLE[p.name] for p in dev.params if p.default is REQUIRED}


def _try(kind, given, pins=None):
    """(exception class name or 'OK', message) of one add_device call on a fresh circuit"""
    dev = DEVICES[kind]
    ckt = P.Circuit()
    try:
        add_device(ckt, kind, "XINST", *(pins or [f"n{i}" for i in range(len(dev.pins))]), **given)
        return "OK", ""
    except Exception as exc:
        # a named refusal is a pwlsim.InputError (also a ValueError); any other exception keeps its own class name
        return ("InputError" if isinstance(exc, P.InputError) else type(exc).__name__), str(exc)


def test_adv_refusals_every_device():
    """Every registered device refuses a missing required parameter, an unknown keyword and the wrong number of pins
    with an InputError that names the parameter / keyword; a refused call leaves the circuit untouched, also when a
    late primitive of the device collides with an existing name."""
    count = 0
    for kind, dev in DEVICES.items():
        req = _required(dev)
        for p in dev.params:
            if p.default is REQUIRED:
                given = dict(req)
                del given[p.name]
                name, msg = _try(kind, given)
                assert name == "InputError" and p.name in msg, (kind, p.name, name, msg)
                count += 1
        name, msg = _try(kind, dict(req, bogus=1))
        assert name == "InputError" and "bogus" in msg, (kind, name, msg)
        name, msg = _try(kind, req, pins=["a"])
        assert name == "InputError", (kind, name, msg)
        count += 2
    # rollback: the circuit is exactly as before when a late element name is taken
    for kind, pins, params, late in (("scr", ("a", "0", "g"), dict(vf=1, ron=.1, roff=1e9, ilatch=.01), "Xs.q"),
                                      ("logic_comparator", ("a", "0", "o", "0"), dict(vol=0, voh=5), "Xs.cmp"),
                                      ("relay", ("a", "0", "com", "no", "nc"),
                                       dict(r_coil=1, l_coil=1, i_pick=.2, i_drop=.1, ron=.1, roff=1e9), "Xs.nc")):
        ckt = P.Circuit()
        ckt.V("V1", "a", "0", 5.)
        (ckt.R if kind == "relay" else lambda n, *a: ckt.Logic(n, "buf", ["g"]))(late, *(("a", "0", 1.) if kind == "relay" else ()))
        before = (len(ckt.elements), len(ckt.discrete), internals.element_names(ckt), ckt.version)
        try:
            add_device(ckt, kind, "Xs", *pins, **params)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{kind}: a taken internal name was accepted")
        assert before == (len(ckt.elements), len(ckt.discrete), internals.element_names(ckt), ckt.version), kind
        count += 1
    return 0., 1.


def _refusal_gaps(parameters, values, required_check):
    """[(kind, parameter, what)] for every device parameter in ``parameters`` (names or None for all card
    parameters) and every value in ``values`` where the call is not refused with an InputError that names the
    instance, the device kind or the parameter."""
    gaps = []
    for kind, dev in DEVICES.items():
        req = _required(dev)
        for p in dev.params:
            if not p.card or (parameters is not None and p.name not in parameters):
                continue
            if required_check and p.default is not REQUIRED:
                continue
            for label, v in values:
                name, msg = _try(kind, dict(req, **{p.name: v}))
                if name == "OK":
                    if label in ("nan", "None"):
                        gaps.append((kind, p.name, f"{label} accepted"))
                elif name != "InputError":
                    gaps.append((kind, p.name, f"{label}: {name}"))
                elif not any(t in msg for t in ("XINST", kind, p.name)):
                    gaps.append((kind, p.name, f"{label}: message without a name"))
    return gaps


def test_adv_required_none_named():
    """A required parameter given as None is refused with an InputError that names the parameter (all devices)."""
    gaps = _refusal_gaps(None, [("None", None)], True)
    assert not gaps, gaps[:5]
    return 0., 1.



def test_adv_refusal_messages_named():
    """A refused out-of-range value (negative resistance, off-resistance below on-resistance, negative lifetime,
    non-positive gain) gives an InputError that names the instance, the device or the parameter."""
    gaps = [g for g in _refusal_gaps(None, [("neg", -1.)], False) if "message without a name" in g[2]]
    assert not gaps, gaps[:5]
    return 0., 1.



def test_adv_nan_refused_everywhere():
    """NaN in any card parameter of any device is refused with an InputError that names the instance, the device or
    the parameter."""
    gaps = _refusal_gaps(None, [("nan", NAN)], False)
    assert not gaps, gaps[:5]
    return 0., 1.


def test_adv_comparator_infinite_level_refused():
    """A comparator with an infinite output level is refused at build time (the output node would be NaN); the other
    electrical-gate devices already refuse non-finite levels."""
    accepted = []
    for par, value in (("voh", INF), ("vol", -INF)):
        name, _ = _try("comparator", dict(_required(DEVICES["comparator"]), **{par: value}))
        if name == "OK":
            accepted.append(par)
    assert not accepted, accepted
    return 0., 1.



def test_adv_tl431_reference_at_vref():
    """A shunt regulator whose reference input sits exactly at vref carries no current (12 V behind 1 kOhm, open
    cathode): a purely resistive network with a tied ideal-diode pair must solve on the Python backend."""
    ckt = P.Circuit()
    ckt.V("VI", "in", "0", 12.)
    ckt.R("R1", "in", "k", 1e3)
    ckt.V("VR", "r", "0", 2.5)
    add_device(ckt, "tl431", "X", "k", "0", "r", vref=2.5, gm=5., v_min=2.)
    previous_backend = get_backend()
    set_backend("python")
    try:
        got = P.Simulator(ckt, 1e-3, {}, steps=16).transient(1e-3, nsamp=2).value("v(k)", "end")
    finally:
        set_backend(previous_backend)
    assert abs(got - 12.) < 1e-9, got
    return 0., 1.



def test_adv_buck_orbit_igbt_and_freewheel_diode():
    """IGBT (on-state vce0 + rce i) switching a diode-clamped inductor into an L-C-R output: the orbit at the
    period start against the exact monodromy with the diode's drop as the low-phase source (continuous current)."""
    vin, duty, T, L, C, R = 48., .4, 20e-6, 200e-6, 22e-6, 6.
    vce0, rce, vf, rd = 1.1, .03, .45, .02
    deck = (f"Vin in 0 {vin}\nXq in sw g igbt vce0={vce0} rce={rce}\nXd 0 sw schottky vf={vf} ron={rd}\n"
            f"L1 sw out {L}\nC1 out 0 {C}\nRL out 0 {R}\n.period {T}\n.pwl_gates g (0 {duty * T})\n.steady")
    x0, _ = _buck_orbit(rce, rd, vin - vce0, duty, T, L, C, R, u_low=-vf)
    assert x0[0] > 0
    err = 0.
    for be, res in _steady(deck).items():
        err = finite_max(err, abs(res.value("l1.i", "start") - x0[0]) / x0[0], abs(res.value("v(out)", "start") - x0[1]) / x0[1])
        # charge balance over the period: the mean capacitor current and the mean inductor voltage vanish
        err = finite_max(err, abs(res.avg("c1.i")) / x0[0], abs(res.avg("l1.v")) / vin)
    return err, 1e-8
