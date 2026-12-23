"""Registered devices (pwlx.devices.library) against closed forms.

Test template: a case is one deck with X cards naming registered devices, a stop time and the closed-form values of
some outputs at the stop time. Every case runs four ways - the Python builder (add_device for each X card, the rest
of the deck through the netlist's own build) and the netlist route (X card expanded by the elaborator), each on the
Python and the C++ backend - and the worst relative deviation from the closed form is reported. Probes are top-level
names, so both routes read the same outputs.
"""

from tests.support.numeric import finite_max
from dataclasses import replace
import math

import numpy as np
import pwlsim as P
from pwlsim import get_backend, set_backend

import pwlx.netlist as N
from pwlx.netlist.circuit import build
from pwlx.netlist.expression import evaluate
from pwlx.netlist.syntax import Element
from pwlx.devices.library import DEVICES, REQUIRED, add_device, describe, diode_count, subcircuit_text

BACKENDS = ("python", "cpp")
TOL = 1e-10
E1 = math.exp(-1.)


def _python_route(text, stop):
    doc = N.parse(text + f"\n.tran {stop!r}")
    deck = N.elaborate(doc)
    top = replace(deck, elements=tuple(d for d in deck.elements if ":" not in d.name))
    ckt, gates, triggers, _ = build(top, False, stop)
    assert not triggers
    stamps = []
    for c in doc.cards:
        if isinstance(c, Element) and c.kind == "x":
            params = {b.name: evaluate(b.expr, lambda n: deck.parameters[n]) for b in c.params}
            stamps.append(add_device(ckt, c.refs[0], c.name, *c.nodes, **params))
    for s in stamps:
        gates.update(s.controls.initial)
    sim = P.Simulator(ckt, deck.period or stop, gates, steps=16)
    for s in stamps:
        s.controls.attach(sim)
    return sim


def _netlist_route(text, stop):
    return N.simulator(N.elaborate(N.parse(text + f"\n.tran {stop!r}")), steps=16)


def values(text, probes, stop):
    """{(route, backend): [value of each probe at stop]}"""
    out = {}
    for route, make in (("python", _python_route), ("netlist", _netlist_route)):
        for be in BACKENDS:
            previous_backend = get_backend()
            set_backend(be)
            try:
                sim = make(text, stop)
                result = sim.transient(stop, nsamp=2)
                st = sim.backend_stats()
                assert st["fallback"] == {} and st["python" if be == "cpp" else "cpp"] == 0, st
                out[route, be] = [result.value(p, "end") for p in probes]
            finally:
                set_backend(previous_backend)
    return out


def case(text, expected, stop=1e-3, scale=None):
    """Worst |value - closed form| / scale over the four runs (scale: the largest |closed form|)."""
    probes = list(expected)
    ref = np.array([expected[p] for p in probes], float)
    scale = scale or float(np.max(np.abs(ref)))
    got = values(text, probes, stop)
    return finite_max(float(np.max(np.abs(np.array(v) - ref))) for v in got.values()) / scale


def worst(*deviations):
    return finite_max(deviations), TOL


# ------------------------------------------------------------------------------------------------ diodes

def test_diode_forward_reverse_junction():
    i = 4.3 / 100.1
    rc = -5 * (1 - E1)                       # reverse-biased cj = 1 uF charged through 1 kOhm, t = RC
    return worst(case("V1 in 0 5 | R1 in a 100 | Xd a 0 diode vf=.7 ron=.1".replace(" | ", "\n"),
                      {"v(a)": .7 + .1 * i}),
                 case("V1 in 0 -5\nR1 in a 100\nXd a 0 diode vf=.7 ron=.1 roff=1meg", {"v(a)": -5e6 / (1e6 + 100)}),
                 case("V1 in 0 -5\nR1 in a 1k\nXd a 0 diode vf=.7 cj=1u", {"v(a)": rc}))


def test_diode_forward_recovery():
    """fr_r || L (L = fr_r fr_tau) in series: a current step I = 1 A from zero gives an excess drop
    fr_r I e^(-t / fr_tau) above vf + ron I."""
    return worst(case("I1 0 a 1\nXd a 0 diode vf=.7 ron=.1 fr_r=2 fr_tau=1m", {"v(a)": .8 + 2 * E1}))


def test_schottky_led():
    return worst(case("V1 in 0 5\nR1 in a 100\nXd a 0 schottky vf=.3 ron=.05", {"v(a)": .3 + .05 * 4.7 / 100.05}),
                 case("V1 in 0 5\nR1 in a 330\nXd a 0 led vf=1.8 ron=10", {"v(a)": 1.8 + 10 * 3.2 / 340}))


def test_zener_tvs_both_polarities():
    iz, i_f = (12 - 5.1) / 1002, (5 - .7) / 1000.1
    z = "V1 in 0 {v}\nR1 in k 1k\nXz 0 k zener vz=5.1 rz=2 vf=.7 ron=.1"
    t = "V1 in 0 {v}\nR1 in a 100\nXt a 0 tvs vbr=6 vbr_rev=8 rd=1"
    return worst(case(z.format(v=12), {"v(k)": 5.1 + 2 * iz}),
                 case(z.format(v=-5), {"v(k)": -(.7 + .1 * i_f)}),
                 case(t.format(v=10), {"v(a)": 6 + 4 / 101}),
                 case(t.format(v=-10), {"v(a)": -(8 + 2 / 101)}))


def test_bridges():
    i1 = 8 / 100.2
    ip, i_n = 9 / 50.1, 4 / 50.1        # star point at ground: a -> dp1 -> RL, RN -> dn2 -> b
    b = "V1 ac1 ac2 {v}\nXb ac1 ac2 p 0 bridge vf=1 ron=.1\nRL p 0 100"
    return worst(case(b.format(v=10), {"v(p)": 100 * i1}),
                 case(b.format(v=-10), {"v(p)": 100 * i1}),
                 case("Va a 0 10\nVb b 0 -5\nVc c 0 2\nXb a b c p n bridge3 vf=1 ron=.1\nRL p 0 50\nRN n 0 50\n"
                      "Xc a b c q m bridge3 vf=1 ron=.1\nRQ q 0 50\nRM m 0 50",          # twelve ideal diodes
                      {"v(p)": 50 * ip, "v(n)": -50 * i_n, "v(q)": 50 * ip, "v(m)": -50 * i_n}))


# ------------------------------------------------------------------------------------------------ switches

def test_mosfet_gate_signal():
    i = (5 - .7) / 10.05
    return worst(case("V1 in 0 10\nR1 in d 10\nXm d 0 g mosfet ron=.1\n.pwl_gates g 1", {"v(d)": 1 / 10.1}),
                 case("V1 in 0 -5\nR1 in d 10\nXm d 0 g mosfet ron=.1 body_vf=.7 body_ron=.05\n.pwl_gates g 0",
                      {"v(d)": -(.7 + .05 * i)}),
                 case("V1 in 0 10\nR1 in d 1k\nXm d 0 g mosfet ron=.1 coss=1u\n.pwl_gates g 0",
                      {"v(d)": 10 * (1 - E1)}))


_COSS_POINTS = dict(coss_v1=0., coss_q1=0., coss_v2=10., coss_q2=10e-9, coss_v3=50., coss_q3=14e-9, coss_v4=100.,
                    coss_q4=16.5e-9)
_COSS = " ".join(f"{k}={v!r}" for k, v in _COSS_POINTS.items())


def test_mosfet_coss_card():
    """C_oss as a PWL charge curve through card points (coss_v1, coss_q1) .. (1 nF to 10 V, 0.1 nF to 50 V, 0.05 nF
    beyond): the channel (ron 10 mOhm) opens at 1 us with v(d) = 100 ron / (100 + ron), then 100 V charges C_oss
    through 100 Ohm; segment k is crossed in R C_k ln((V - v_a) / (V - v_b)), on the last one v = V - 50 e^(-(t -
    t1 - t2) / (R C3)): 30 ns after the opening.  The ChargeCurve given as coss_curve (Python) stamps the same
    elements (same samples on both backends); coss with the points, unpaired points and a curve without (0, 0) are
    refused."""
    from pwlx.devices import ChargeCurve
    from pwlsim import InputError
    R, V, C1, C2, C3 = 100., 100., 1e-9, 1e-10, 5e-11
    v0 = V * .01 / (R + .01)
    t1, t2 = R * C1 * math.log((V - v0) / (V - 10.)), R * C2 * math.log(90. / 50.)
    deck = f"V1 in 0 100\nR1 in d 100\nXm d 0 g mosfet ron=.01 {_COSS}\n.pwl_gates g (0 1u)\n.period 2u"
    dev = case(deck, {"v(d)": V - 50. * math.exp(-(30e-9 - t1 - t2) / (R * C3))}, stop=1.03e-6)
    curve = ChargeCurve([0., 10., 50., 100.], [0., 10e-9, 14e-9, 16.5e-9])
    for be in BACKENDS:
        samples = []
        for params in (dict(coss_curve=curve), _COSS_POINTS):
            c = P.Circuit()
            c.V("V1", "in", "0", 100.)
            c.R("R1", "in", "d", 100.)
            add_device(c, "mosfet", "M", "d", "0", "g", ron=.01, **params)
            r = P.Simulator(c, 2e-6, {"g": ((0., 1e-6),)}, backend=be).transient(1.03e-6, nsamp=64)
            samples.append(r.samples("v(d)")[1])
        dev = finite_max(dev, float(np.max(np.abs(samples[0] - samples[1]))) / V)
    for bad, word in ((dict(coss=1e-9, coss_v1=0., coss_q1=0., coss_v2=1., coss_q2=1e-9), "one of"),
                      (dict(coss_v1=0., coss_q1=0., coss_v2=1.), "pairs"),
                      (dict(coss_v1=1., coss_q1=1e-9, coss_v2=2., coss_q2=2e-9), "(0, 0)")):
        try:
            add_device(P.Circuit(), "mosfet", "M", "d", "0", "g", ron=.01, **bad)
        except InputError as exc:
            assert word in str(exc), (bad, str(exc))
        else:
            raise AssertionError(f"accepted {bad}")
    return worst(dev)


def test_mos_threshold():
    """nmos on / off by v_gs; a gate ramp 0 -> 5 V over 1 ms crosses vth = 2 V at 0.4 ms: the precharged drain
    (10 V on 1 uF) then discharges toward 5 V with tau = (1k || 1k) 1 uF for 0.6 ms."""
    n = "VG g 0 {vg}\nV1 in 0 10\nR1 in d 10\nXm d g 0 nmos ron=.1 vth=2 init={init}"
    ramp = ("VG g 0 PWL(0 0 1m 5)\nV1 in 0 10\nR1 in d 1k\nC1 d 0 1u IC=10\nXm d g 0 nmos ron=1k vth=2")
    return worst(case(n.format(vg=5, init=1), {"v(d)": 1 / 10.1}),
                 case(n.format(vg=1, init=0), {"v(d)": 10.}),
                 case(ramp, {"v(d)": 5 + 5 * math.exp(-.6e-3 / .5e-3)}),
                 case("VS s 0 10\nVG g 0 5\nXm d g s pmos ron=.1 vth=2 init=1\nRL d 0 10", {"v(d)": 100 / 10.1}),
                 case("VS s 0 10\nVG g 0 9\nXm d g s pmos ron=.1 vth=2\nRL d 0 10", {"v(d)": 0.}, scale=10.))


def test_bidirectional_switch():
    s = "V1 in 0 {v}\nXb in out g bidirectional_switch ron=.1 roff=1e9\nRL out 0 100\n.pwl_gates g {g}"
    return worst(case(s.format(v=5, g=1), {"v(out)": 5 * 100 / 100.2}),
                 case(s.format(v=-5, g=1), {"v(out)": -5 * 100 / 100.2}),
                 case(s.format(v=5, g=0), {"v(out)": 5 * 100 / (100 + 2e9)}, scale=5.))


def test_igbt():
    """On: v_ce = vce0 + rce i; off: blocking both ways without the diode; reverse with the anti-parallel diode;
    tail: on for 500 us (= 50 tail_tau, tail settled at tail_fraction i_ch), then i_tail = 0.2 i_ch e^(-t / 10 us)
    through the 10 Ohm load."""
    i = 99 / 10.05
    i_ch = 99 / (10 * 1.2 + .05)
    q = "V1 in 0 {v}\nR1 in c 10\nXq c 0 g igbt vce0=1 rce=.05{extra}\n.pwl_gates g {g}"
    tail = "V1 in 0 100\nR1 in c 10\nXq c 0 g igbt vce0=1 rce=.05 tail_fraction=.2 tail_tau=10u\n" \
           ".pwl_gates g (0 500u)"
    return worst(case(q.format(v=100, g=1, extra=""), {"v(c)": 1 + .05 * i}),
                 case(q.format(v=100, g=0, extra=""), {"v(c)": 100.}),
                 case(q.format(v=-10, g=1, extra=""), {"v(c)": -10.}),
                 case(q.format(v=-10, g=0, extra=" dvf=1.5 dron=.02"), {"v(c)": -(1.5 + .02 * 8.5 / 10.02)}),
                 case(q.format(v=100, g=1, extra=" coes=1n"), {"v(c)": 1 + .05 * i}),
                 case(tail, {"v(c)": 1 + .05 * i_ch}, stop=400e-6),
                 case(tail, {"v(c)": 100 - 10 * .2 * i_ch * E1}, stop=510e-6, scale=100.))


# ------------------------------------------------------------------------------------------------ bipolar

def _saturation(bf, br, rbe, rbc, vb, rb, vcc, rc, vbe=.7, vbc=.5):
    """NPN with both junctions on: unknowns v_b, v_c, i_f (b -> e), i_r (b -> c)."""
    a = np.array([[1, 0, -rbe, 0], [1, -1, 0, -rbc], [1 / rb, 0, 1, 1], [0, 1 / rc, bf, -(1 + br)]], float)
    rhs = np.array([vbe, vbc, vb / rb, vcc / rc])
    return np.linalg.solve(a, rhs)


def test_npn_pnp_regions():
    q = "VC vc 0 10\nRC vc c 1k\nVB vb 0 {vb}\nRB vb b {rb}\nXq c b 0 npn bf=50 br={br} vbe=.7 vbc=.5 " \
        "rbe={rbe} rbc={rbc}"
    vb, vc, i_f, i_r = _saturation(50, 1, 10, 10, 5, 4.3e3, 10, 1e3)
    assert i_f > 0 and i_r > 0
    p = "VE e 0 10\nVB vb 0 5\nRB vb b {rb}\nXq c b e pnp bf=50 vbe=.7 vbc=.5\nRC c 0 1k"
    return worst(case(q.format(vb=0, rb="10k", br=0, rbe=0, rbc=0), {"v(c)": 10.}),
                 case(q.format(vb=5, rb="43k", br=0, rbe=0, rbc=0), {"v(c)": 5., "v(b)": .7}),
                 case(q.format(vb=5, rb="4.3k", br=2, rbe=0, rbc=0), {"v(c)": .2, "v(b)": .7}, scale=10.),
                 case(q.format(vb=5, rb="4.3k", br=1, rbe=10, rbc=10), {"v(c)": vc, "v(b)": vb}, scale=10.),
                 case(p.format(rb="43k"), {"v(c)": 5.}),
                 case(p.format(rb="4.3k"), {"v(c)": 9.8}))


def test_bjt_switch():
    """BJT switch: base driven through 4.3 kOhm by a 0 / 5 V pulse (on for 0.5 ms of 1 ms): saturated at
    v_ce = vbe - vbc = 0.2 V while the drive is high, cut off at 10 V while it is low (storage time neglected:
    the model has no stored base charge)."""
    s = "VC vc 0 10\nRC vc c 1k\nVB vb 0 PULSE(0 5 0 0 0 .5m 1m)\nRB vb b 4.3k\nXq c b 0 npn bf=50 vbe=.7 vbc=.5"
    return worst(case(s, {"v(c)": .2}, stop=.25e-3, scale=10.), case(s, {"v(c)": 10.}, stop=.75e-3))


def test_darlington_opto():
    ib = (5 - 1.4) / 1e6
    d = "VC vc 0 10\nRC vc c 1k\nVB vb 0 5\nRB vb b {rb}\nXq c b 0 darlington bf1=20 bf2=30 vbe=.7 vbc=.5"
    o = "VL a 0 5\nRL a an 1k\nXo an 0 c 0 opto led_vf=1.2 ctr=.5 bf=100 vbe=.7 vbc=.5\nVC vc 0 10\nRC vc c {rc}"
    return worst(case(d.format(rb="1meg"), {"v(c)": 10 - 1e3 * (20 + 30 + 600) * ib}),
                 case(d.format(rb="10k"), {"v(c)": .9}, scale=10.),
                 case(o.format(rc="1k"), {"v(c)": 10 - 1e3 * .5 * 3.8e-3}),
                 case(o.format(rc="10k"), {"v(c)": .2}, scale=10.))


# ------------------------------------------------------------------------------------------------ analog ICs

def test_opamp():
    """Finite-gain non-inverting stage, saturation at voh, follower step with the gbw pole (closed-loop tau =
    gain / (2 pi gbw (1 + gain)) = 1 ms), slew-limited follower (pole node x(t) = lim R (1 - e^(-t / RC)) while the
    input clamp is active, lim = slew C, R = gain, C = 1 / (2 pi gbw))."""
    amp = "VI in 0 {v}\nXa in fb out 0 opamp gain=1000 vol=-5 voh=5\nRF out fb 9k\nRG fb 0 1k"
    gbw = 10 / (2 * math.pi * 1e-3 * 11)
    lim, r, c = 1e3 / (2 * math.pi * 1e6), 1e5, 1 / (2 * math.pi * 1e6)
    return worst(case(amp.format(v=.1), {"v(out)": .1 * 1000 / 101}),
                 case(amp.format(v=1), {"v(out)": 5.}),
                 case(amp.format(v=-1), {"v(out)": -5.}),
                 case(f"VI in 0 1\nXa in out out 0 opamp gain=10 gbw={gbw!r} vol=-5 voh=5",
                      {"v(out)": 10 / 11 * (1 - E1)}),
                 case("VI in 0 1\nXa in out out 0 opamp gain=1e5 gbw=1meg vol=-5 voh=5 slew=1k",
                      {"v(out)": lim * r * (1 - math.exp(-.5e-3 / (r * c)))}, stop=.5e-3))


def test_comparator():
    """Ramp 0 -> 2 V over 1 ms against 1 V with hysteresis half-width 0.2 V: high after 0.6 ms; falling ramp
    2 -> 0 V: low after 0.6 ms (output 5 V behind 10 Ohm into 1 kOhm)."""
    up = "VI in 0 PWL(0 0 1m 2)\nVR ref 0 1\nXc in ref out 0 comparator vol=0 voh=5 rout=10 vh=.2\nRL out 0 1k"
    down = "VI in 0 PWL(0 2 1m 0)\nVR ref 0 1\nXc in ref out 0 comparator vol=0 voh=5 rout=10 vh=.2 init=1\n" \
           "RL out 0 1k"
    high = 5 * 1000 / 1010
    return worst(case(up, {"v(out)": 0.}, stop=.55e-3, scale=5.), case(up, {"v(out)": high}),
                 case(down, {"v(out)": high}, stop=.55e-3), case(down, {"v(out)": 0.}, scale=5.))


def test_tl431():
    """Regulating: (12 - v_k) / 1k = 5 (v_k / 2 - 2.5) + v_k / 20k; saturated: v_k = v_min + ron i; current
    limit: i_k = i_max; below the reference: off (plain divider)."""
    reg = "VI in 0 {v}\nR1 in k 1k\nXu k 0 r tl431 vref=2.5 gm=5 v_min=2\nRA k r 10k\nRB r 0 10k"
    forced = "VI in 0 12\nR1 in k {r}\nVR r 0 3\nXu k 0 r tl431 vref=2.5 gm=5 v_min=2 {extra}"
    return worst(case(reg.format(v=12), {"v(k)": 12.512 / 2.50105}),
                 case(reg.format(v=3), {"v(k)": 3 * 20 / 21}),
                 case(forced.format(r="1k", extra="ron=1"), {"v(k)": 2 + 10 / 1001}),
                 case(forced.format(r=100, extra="i_max=10m"), {"v(k)": 11.}))


def test_gyrator():
    """Port 2 loaded by 1 kOhm: port 1 sees 1 / (g^2 R2) = 1 kOhm, v2 = g R2 v1."""
    return worst(case("V1 in 0 1\nRS in p1 1k\nXg p1 0 p2 0 gyrator g=1m\nR2 p2 0 1k", {"v(p1)": .5, "v(p2)": .5}))


# ------------------------------------------------------------------------------------------------ registry

# a value of every required parameter of every kind
SAMPLE = {"bf": 50, "bf1": 20, "bf2": 30, "vbe": .7, "vbc": .5, "vz": 5, "vbr": 6, "ron": .1, "vth": 2,
          "roff": 1e9, "led_vf": 1.2, "ctr": .5, "gain": 1e3, "vol": 0, "voh": 5, "rout": 10, "vref": 2.5,
          "gm": 5, "v_min": 2, "g": 1e-3, "vf": 1.8, "r_coil": 100, "l_coil": 1, "i_pick": .06,
          "i_drop": .02, "ilatch": 1e-3, "v1": -1, "i1": -1, "v2": 1, "i2": 1, "x1": -1, "y1": -1, "x2": 1, "y2": 1,
          "lo": -1, "hi": 1, "rise": 1, "fall": 1, "f1": -1, "f2": 1, "vp": -2, "idss": 1}


def _required(dev):
    return {p.name: SAMPLE[p.name] for p in dev.params if p.default is REQUIRED}


# source voltages behind the pins [V], by pin position: a comparator that starts with its initial (low) output, a
# shunt regulator above its reference
BIAS = (3., .5, 1.2, -.7, 2.)
BIAS_OF = {"comparator": (.5, 3., 1.2, -.7), "tl431": (6., 0., 3.)}


def test_every_kind_through_add_device():
    """Every registered kind: add_device and the netlist X card give the same pin voltages, each pin driven by a
    source behind 100 Ohm and each gate pin held high."""
    deviations = []
    for name, dev in DEVICES.items():
        cards = [f"V{k} s{k} 0 {bias}\nR{k} s{k} {pin}{k} 100"
                 for k, (pin, bias) in enumerate(zip(dev.pins, BIAS_OF.get(name, BIAS))) if pin not in dev.signals]
        nodes = [pin if pin in dev.signals else f"{pin}{k}" for k, pin in enumerate(dev.pins)]
        given = " ".join(f"{key}={value}" for key, value in _required(dev).items())
        cards.append(f"X1 {' '.join(nodes)} {name} {given}")
        cards += [f".pwl_gates {pin} 1" for pin in dev.signals]
        probes = [f"v({node})" for pin, node in zip(dev.pins, nodes) if pin not in dev.signals]
        got = values("\n".join(cards), probes, 1e-3)
        ref = np.array(got["netlist", "cpp"])
        deviations.append(finite_max(float(np.max(np.abs(np.array(v) - ref))) for v in got.values())
                          / float(np.max(np.abs(ref))))
    return worst(*deviations)


def test_registry_contract():
    """Every device: documented parameters with units, a card form that parses for its required parameters, an
    ideal-diode count; unknown and missing parameters are refused; a refused build leaves the circuit unchanged."""
    count = 0
    for name, dev in DEVICES.items():
        assert dev.summary and dev.limits and set(dev.writers) == {"ngspice", "simplis", "plecs"}, name
        assert all(p.unit and p.doc for p in dev.params), name
        given = _required(dev)
        N.parse(subcircuit_text(name, given))
        assert diode_count(name, **given) >= 0, name
        count += 1
    assert "npn (c, b, e)" in describe("npn")
    ckt = P.Circuit()
    for bad in ({"bf": 50, "vbe": .7}, {"bf": 50, "vbe": .7, "vbc": .5, "beta": 3}):
        try:
            add_device(ckt, "npn", "Q1", "c", "b", "e", **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {bad}")
    try:
        add_device(ckt, "opamp", "A1", "p", "n", "o", "r", gain=1e3, vol=0, voh=5, slew=1e6)
    except ValueError:
        pass
    else:
        raise AssertionError("slew without gbw accepted")
    assert not ckt.elements and count == len(DEVICES)
    return 0., TOL
