"""Independent reference fixtures and validation operating points."""
from dataclasses import dataclass,field,replace
from pathlib import Path

import numpy as np
import pwlx.netlist as N
from tests.netlist.corpus_reference import reference_cases


@dataclass
class Case:
    group: str
    name: str
    deck: object
    probe: str
    theory: dict=field(default_factory=dict)
    native: object=None
    extra: tuple=()
    external: object=None
    tag: str=""
    points: int=512
    transform: object=None
    names: tuple=()
    ng_deck: object=None
    theory_rtol: float=1e-11
    readouts: dict=field(default_factory=dict)


def corpus():
    refs=reference_cases()
    for path in sorted((Path(__file__).resolve().parents[1]/"netlist"/"corpus").glob("*.cir")):
        c=refs[path.stem]
        deck=N.elaborate(N.load(path))
        key="phasor" if c.kind=="ac" else c.metric
        theory={(c.probe,key):c.expected}
        if path.stem in ("clocked_switch","multi_interval","fullbridge_rectifier","pulse_current","pulse_voltage"):
            from .metrics import phase_mesh
            phase=(phase_mesh(c.stop,deck)/.001)%1.
            if path.stem=="clocked_switch":
                high=(phase<.25)|(phase>.75);duty=.5
            elif path.stem=="multi_interval":
                high=(phase<.125)|((phase>.5)&(phase<.625));duty=.25
            else:
                high=phase<.5;duty=.5
            if "switch" in path.stem or path.stem=="multi_interval":
                pairs={"v(out)":(6.,2.),"s1.i":(2.,2/3),"s1.v":(2.,6.)}
            elif path.stem=="pulse_current":
                pairs={"v(out)":(2.,0.),"i1.i":(.002,0.)}
            elif path.stem=="pulse_voltage":
                pairs={"v(src)":(4.,-2.),"v1.v":(4.,-2.)}
            else:
                pairs={"rload.v":(c.expected,c.expected)}
                for j,U in enumerate((8.,-8.)):
                    plus=(U+c.expected)/2; minus=(U-c.expected)/2
                    currents={}
                    for n,v in [("dap",U-plus),("dbp",-plus),("dma",minus-U),("dmb",minus)]:
                        current=(v-.5)/.25 if v>.5 else v/1024
                        currents[n]=current
                        pairs.setdefault(n+".i",[0.,0.])[j]=current
                        pairs.setdefault(n+".v",[0.,0.])[j]=v
                    for n,V in [("sp",8.),("sn",-8.)]:
                        pairs.setdefault(n+".v",[0.,0.])[j]=V-U
                        pairs.setdefault(n+".i",[0.,0.])[j]=currents["dap"]-currents["dma"] if U==V else 0.
            for n,(a,b) in pairs.items():
                theory.update({(n,"avg"):duty*a+(1-duty)*b,(n,"rms"):np.sqrt(duty*a*a+(1-duty)*b*b),
                               (n,"min"):min(a,b),(n,"max"):max(a,b),(n,"wave"):np.where(high,a,b)})
        yield Case("corpus",path.stem,deck,c.probe,theory)


def as_time_deck(sim,kind,stop=None):
    from pwlx.netlist.canonical import as_deck
    from pwlx.netlist.deck import Analysis
    deck=as_deck(sim.ckt,sim.T,sim.gates)
    return replace(deck,analysis=Analysis(deck.pos,kind,() if kind=="steady" else (stop or sim.T,)))


def writer_checks():
    from math import sqrt
    d=N.elaborate(N.parse('Vrail "~gate_g" 0 8\nSload "~gate_g" o g sw\nRload o 0 3\n'
                          '.model sw SW(ron=1 roff=9)\n.pwl_gates g 1\n.tran 1m'))
    yield Case("writer","reserved-gate-name",d,"v(o)",{("v(o)","avg"):6.})
    d=N.elaborate(N.parse("V1 in 0 AC 1\nR1 in o 1000\nC1 o 0 1u\n.ac LIST 200 {100*sqrt(2)} 100 200"))
    f=np.array([200,100*sqrt(2),100,200])
    yield Case("writer","arbitrary-ac-list",d,"v(o)",{("v(o)","phasor"):1/(1+2j*np.pi*f*.001)})


def general():
    """Case group of the general-engine round (time-varying sources, blocks, logic, z-domain, ...).
    Three-way cases of the general engine's elements."""
    yield from _g2_cases()
    yield from _g6a_cases()
    yield from _ac_cases()


def _ac_cases():
    """Linear AC of controlled sources, coupled windings, ideal transformers and blocks (pwlsim.ac_analysis of the
    deck's core circuit): every tool reads the same deck through its writer (ngspice .ac, SIMPLIS .AC after its POP,
    PLECS by a transient sine fit).  Closed forms are computed here from the element values."""
    import math
    f = lambda lo, hi, n: np.geomspace(lo, hi, n)
    s = lambda fr: 2j * math.pi * fr

    # 1 Sallen-Key low pass with a VCVS of gain K (stable below K = 1 + (R1 + R2) C2 / (R1 C1) = 1.68)
    R1, R2, C1, C2, K = 1e3, 2.2e3, 47e-9, 10e-9, 1.5
    fr = f(100.0, 100e3, 7)
    H = K / (s(fr)**2 * R1 * R2 * C1 * C2 + s(fr) * ((R1 + R2) * C2 + R1 * C1 * (1 - K)) + 1)
    d = N.elaborate(N.parse("Vi i 0 AC 1\nR1 i a 1k\nR2 a b 2.2k\nC1 a o 47n\nC2 b 0 10n\nE1 o 0 b 0 1.5\n"
                            ".ac LIST " + " ".join("%.17g" % x for x in fr)))
    yield Case("general", "ac-sallen-key", d, "v(o)", {("v(o)", "phasor"): H})

    # 2 multiple-feedback low pass around an opamp of finite gain 1e4 (E: v(o) = -A v(n)); nodal closed form
    A, R1, R2, R3, C1, C2 = 1e4, 10e3, 22e3, 4.7e3, 22e-9, 1e-9
    want = []
    for sk in s(fr):
        M = np.array([[1 / R1 + 1 / R2 + sk * C1 + 1 / R3, -1 / R3 + A / R2], [-1 / R3, 1 / R3 + sk * C2 * (1 + A)]])
        want.append(-A * np.linalg.solve(M, [1 / R1, 0.0])[1])
    d = N.elaborate(N.parse("Vi i 0 AC 1\nR1 i x 10k\nR2 x o 22k\nC1 x 0 22n\nR3 x n 4.7k\nC2 n o 1n\nE1 o 0 0 n 1e4\n"
                            ".ac LIST " + " ".join("%.17g" % x for x in fr)))
    yield Case("general", "ac-mfb-finite-gain", d, "v(o)", {("v(o)", "phasor"): np.array(want)})

    # 3 gyrator of two G sources loaded by C || R: Z = (s C + 1/R) / g^2 at the driven port, in parallel with Rp
    # (a resistance at the driven port: PLECS refuses a current source whose only other path is a current source)
    g, C, R, Rp = 2e-3, 100e-9, 50e3, 1e6
    d = N.elaborate(N.parse("I1 0 p AC 1\nRp p 0 1Meg\nG1 p 0 q 0 2m\nG2 q 0 p 0 -2m\nC1 q 0 100n\nR1 q 0 50k\n"
                            ".ac LIST " + " ".join("%.17g" % x for x in fr)))
    yield Case("general", "ac-gyrator", d, "v(p)", {("v(p)", "phasor"): 1 / (g**2 / (s(fr) * C + 1 / R) + 1 / Rp)})

    # 4 coupled windings with leakage (k = 0.93) and a load; an H readout of the primary current (0 V sensor)
    L1, L2, R1, R2, k = 1e-3, 4e-3, 0.5, 30.0, 0.93
    Mu = k * math.sqrt(L1 * L2)
    fr4 = f(10.0, 100e3, 9)
    zin = R1 + s(fr4) * L1 - (s(fr4) * Mu)**2 / (R2 + s(fr4) * L2)
    d = N.elaborate(N.parse("V1 p 0 AC 1\nR1 p a .5\nVs a m 0\nL1 m 0 1m\nL2 b 0 4m\nR2 b 0 30\nK1 L1 L2 0.93\n"
                            "H1 h 0 Vs 7\nRh h 0 1\n.ac LIST " + " ".join("%.17g" % x for x in fr4)))
    secondary = s(fr4) * Mu * R2 / ((R2 + s(fr4)*L2) * zin)
    yield Case("general", "ac-coupled-leakage", d, "v(h)",
               {("v(h)", "phasor"): 7.0 / zin, ("v(b)", "phasor"): secondary}, names=("v(h)", "v(b)"))

    # 5 type-3 compensator (LAPLACE with an integrator) on an error voltage
    Ki, z1, z2, p1, p2 = 2.5e3, 2 * math.pi * 300, 2 * math.pi * 1.2e3, 2 * math.pi * 9e3, 2 * math.pi * 40e3
    num = [Ki / (z1 * z2), Ki * (1 / z1 + 1 / z2), Ki]
    den = [1 / (p1 * p2), 1 / p1 + 1 / p2, 1.0, 0.0]
    H = np.polyval(num, s(fr)) / np.polyval(den, s(fr))
    d = N.elaborate(N.parse("Ve e 0 AC 1\nRe e 0 1k\nE1 o 0 LAPLACE e 0 (%s) (%s)\nRo o 0 10\n.ac LIST %s"
                            % (" ".join("%.17g" % x for x in num), " ".join("%.17g" % x for x in den),
                               " ".join("%.17g" % x for x in fr))))
    yield Case("general", "ac-type3-laplace", d, "v(o)", {("v(o)", "phasor"): H})

    # 6 PI block (LAPLACE) in a loop around an RC plant: T = C P / (1 + C P)
    kp, ki, R, Cc = 0.8, 3e3, 1e3, 1e-6
    Cs = kp + ki / s(fr)
    Pl = 1 / (1 + s(fr) * R * Cc)
    d = N.elaborate(N.parse("Vr r 0 AC 1\nRr r 0 1k\nE1 u 0 LAPLACE r o (0.8 3k) (1 0)\nR1 u o 1k\nC1 o 0 1u\n"
                            ".ac LIST " + " ".join("%.17g" % x for x in fr)))
    yield Case("general", "ac-pi-loop", d, "v(o)", {("v(o)", "phasor"): Cs * Pl / (1 + Cs * Pl)})

    # 7 ideal transformer 1 : -2.25 with a load, the secondary referenced through 1 GOhm: v(c) - v(d) = n v
    d = N.elaborate(N.parse('V1 a 0 AC 1\n.element XF "T1" (a 0 1) (c d -2.25)\nRl c d 3.4\nRg d 0 1G\n'
                            ".ac LIST " + " ".join("%.17g" % x for x in fr)))
    yield Case("general", "ac-ideal-transformer", d, "rl.v", {("rl.v", "phasor"): np.full(len(fr), -2.25 + 0j)})

    # 8 capacitor across the driven source and two series capacitors (a node without a DC path: its charge is a
    # conserved quantity, the phasor the capacitive divider C1 / (C1 + C2))
    d = N.elaborate(N.parse("V1 a 0 AC 1\nC0 a 0 2u\nC1 a b 1u\nC2 b 0 3u\n.ac LIST " +
                            " ".join("%.17g" % x for x in fr)))
    yield Case("general", "ac-capacitor-loop", d, "v(b)",
               {("v(b)", "phasor"): np.full(len(fr), 0.25 + 0j), ("c0.i", "phasor"): s(fr) * 2e-6},
               names=("v(b)", "c0.i"))


def _pulse_law(t, low, high, delay, rise, fall, width, period):
    u = np.where(t < delay, -1., (t - delay) % period)
    y = np.full_like(t, low, dtype=float)
    y = np.where((u >= 0) & (u < rise), low + (high - low) * u / rise, y)
    y = np.where((u >= rise) & (u < rise + width), high, y)
    y = np.where((u >= rise + width) & (u < rise + width + fall), high + (low - high) * (u - rise - width) / fall, y)
    return y


def _g6a_cases():
    """Source and controlled-source cards. The engine value is the netlist route itself
    (pwlx.netlist.simulate on the core: source laws as generator states, Circuit.E / G / F / H, TF / Integrator
    blocks); every tool reads the same deck through its writer. Closed forms where the response is the source law
    itself (resistive loads); RC responses are judged against the tools' spread."""
    import math
    from .metrics import phase_mesh
    tau = 2 * math.pi

    # 1 repeating PWL with a delay and a one-shot start (R=, TD=) into an RC
    d = N.elaborate(N.parse("V1 a 0 PWL(0 0 .2m 1 .5m -.5 1m 1) R=.2m TD=.1m\nR1 a b 100\nC1 b 0 1u\n.tran 4m"))
    yield Case("general", "g6a-pwl-repeat-rc", d, "v(b)", {})

    # 2 SPICE EXP into an RC (SIMPLIS EXP, ngspice EXP, PLECS C-Script)
    d = N.elaborate(N.parse("V1 a 0 EXP(-1 2 .2m .3m 1.2m .2m)\nR1 a b 100\nC1 b 0 1u\n.tran 3m"))
    yield Case("general", "g6a-exp-rc", d, "v(b)", {})

    # 3 AM into a resistor: the output is the law itself (closed form); SIMPLIS: three native sines
    t = phase_mesh(2e-3, d)
    am = .5 + (2 + 1.8*np.sin(tau*1e3*t + math.radians(30)))*np.sin(tau*10e3*t + math.radians(45))
    d = N.elaborate(N.parse("V1 a 0 AM(.5 2 1.8 1k 10k 0 30 45)\nR1 a 0 10\n.tran 2m"))
    yield Case("general", "g6a-am-r", d, "v(a)", {("v(a)", "wave"): am}, points=4096)

    # 4 SFFM into an RC (tabulated in the engine with its stated error; SIMPLIS has no FM source)
    d = N.elaborate(N.parse("V1 a 0 SFFM(0 1 5k 2 1k)\nR1 a b 100\nC1 b 0 .1u\n.tran 2m"))
    yield Case("general", "g6a-sffm-rc", d, "v(b)", {}, points=4096)

    # 5 SIN with delay, damping and phase (held at VO + VA sin(phase) before the delay) into an RC
    d = N.elaborate(N.parse("V1 a 0 SIN(.2 1 2k .3m 500 60)\nR1 a b 100\nC1 b 0 1u\n.tran 3m"))
    yield Case("general", "g6a-sin-delayed-rc", d, "v(b)", {}, points=2048)

    # 6 linear controlled cards with time-varying controls: VALUE sum of a sine and a pulse, POLY(1) H
    d = N.elaborate(N.parse("V1 a 0 SIN(0 1 1k)\nR1 a 0 1k\nV2 p 0 PULSE(0 1 .1m .1m .1m .3m 1m)\nR2 p 0 1k\n"
                            "E1 e 0 VALUE={2*v(a) - 3*v(p) + 0.5}\nRe e 0 1k\nH1 h 0 POLY(1) v2 .25 2k\nRh h 0 1k\n"
                            ".tran 2m"))
    t = phase_mesh(2e-3, d)
    yield Case("general", "g6a-value-poly", d, "v(e)",
               {("v(e)", "wave"): 2*np.sin(tau*1e3*t) - 3*_pulse_law(t, 0, 1, 1e-4, 1e-4, 1e-4, 3e-4, 1e-3) + .5},
               names=("v(e)", "v(h)"), points=2048)

    # 7 LAPLACE (second-order low pass, E) and INTEG (G into a resistor) driven by a pulse
    d = N.elaborate(N.parse("V1 a 0 PULSE(0 1 .1m .05m .05m .4m 1m)\nR1 a 0 1k\n"
                            "E1 l 0 LAPLACE a 0 (1) ({1/(2*pi*2k)^2} {2*.3/(2*pi*2k)} 1)\nRl l 0 1k\n"
                            "G1 0 n INTEG a 0 2k IC=-.5\nRn n 0 1\n.tran 3m"))
    yield Case("general", "g6a-laplace-integ", d, "v(l)", {}, names=("v(l)", "v(n)"), points=2048)

    # 8 periodic steady state with two commensurate sources (50 Hz and 150 Hz) into an RC: orbit 20 ms
    d = N.elaborate(N.parse("V1 a m SIN(0 10 50)\nV2 m 0 SIN(1 2 150 0 0 30)\nR1 a b 100\nC1 b 0 10u\n"
                            ".period 20m\n.steady"))
    yield Case("general", "g6a-steady-two-sines", d, "v(b)", {})


def _g2_cases():
    """Time-varying sources (design D3).  The deck is what ngspice / SIMPLIS / PLECS get; the engine value
    comes from the core API (Circuit.V with a pwlsim waveform: exact generator states), the native route, never from
    the netlist adapter's per-interval rebuild.  Element names are the deck's (lower case)."""
    import math
    import pwlsim as P
    rect = ".model rect D(vf=0.7 ron=0.05 roff=1e7)\n"

    def diode(c, name, a, k):
        c.D(name, a, k, 0.7, 0.05, 1e7)

    # 1 half-wave rectifier + RC filter, 50 Hz line: avg / peak / ripple / conduction (diode events)
    def half_wave():
        c = P.Circuit("g2 half-wave")
        c.V("v1", "a", "0", P.Sine(10.0, 50.0))
        diode(c, "d1", "a", "out")
        c.C("c1", "out", "0", 100e-6)
        c.R("rload", "out", "0", 200.0)
        return P.Simulator(c, 20e-3, steps=400).steady_state(tol=1e-12, origin=0, nsamp=400)
    deck = N.elaborate(N.parse("V1 a 0 SIN(0 10 50)\nD1 a out rect\n" + rect +
                               "C1 out 0 100u\nRload out 0 200\n.period 20m\n.steady"))
    yield Case("general", "g2-half-wave-rc", deck, "v(out)", {}, half_wave)

    # 2 bridge rectifier with C filter (floating source, grounded negative rail)
    def bridge():
        c = P.Circuit("g2 bridge")
        c.V("v1", "a", "b", P.Sine(10.0, 50.0))
        diode(c, "d1", "a", "p")
        diode(c, "d2", "b", "p")
        diode(c, "d3", "0", "a")
        diode(c, "d4", "0", "b")
        c.C("c1", "p", "0", 220e-6)
        c.R("rload", "p", "0", 100.0)
        return P.Simulator(c, 20e-3, steps=400).steady_state(tol=1e-12, origin=0, nsamp=400)
    deck = N.elaborate(N.parse("V1 a b SIN(0 10 50)\nD1 a p rect\nD2 b p rect\nD3 0 a rect\nD4 0 b rect\n" + rect +
                               "C1 p 0 220u\nRload p 0 100\n.period 20m\n.steady"))
    yield Case("general", "g2-bridge-rc", deck, "v(p)", {}, bridge)

    # 3 PFC-type boost behind a bridge: 50 Hz line, open-loop 100 kHz gate (duty 0.5), orbit 20 ms = 2000 periods
    def pfc(continuous=True):
        def rectifier(name, a, k):
            if not continuous:
                diode(c, name, a, k)
                return
            # The tools use a continuous two-line characteristic. The leakage
            # branch carries v/Roff in both modes. The parallel diode carries
            # max(0, (v - Vf)/Ron - v/Roff), turning off at the intersection.
            vf, ron, roff = 0.7, 0.05, 1e7
            conductance = 1/ron - 1/roff
            c.R("leak"+name, a, k, roff)
            c.D(name, a, k, (vf/ron)/conductance, 1/conductance, math.inf)

        c = P.Circuit("g2 pfc boost")
        c.V("v1", "a", "b", P.Sine(100.0, 50.0))
        rectifier("d1", "a", "p")
        rectifier("d2", "b", "p")
        rectifier("d3", "0", "a")
        rectifier("d4", "0", "b")
        c.L("l1", "p", "x", 1e-3)
        c.SW("s1", "x", "0", 0.05, 1e7, gate="g")
        rectifier("d5", "x", "out")
        c.C("c1", "out", "0", 20e-6)
        c.R("rload", "out", "0", 500.0)
        c.V("vg", "gc", "0", P.Pulse(0.0, 1.0, 0.0, 0.0, 0.0, 5e-6, 10e-6))
        sim = P.Simulator(c, 10e-6, gates=P.pwm(10e-6, 0.5, hi="g", lo=None), steps=50)
        return sim.steady_state(tol=1e-10, origin=0, nsamp=2)
    pfc_body = ("V1 a b SIN(0 100 50)\nD1 a p rect\nD2 b p rect\nD3 0 a rect\nD4 0 b rect\n" + rect +
                "L1 p x 1m\n%s\nS1 x 0 gc 0 swg\n.model swg SW(ron=0.05 roff=1e7 vt=0.5%s)\nD5 x out rect\n"
                "C1 out 0 20u\nRload out 0 500\n.period 20m\n.steady")
    # SIMPLIS needs a positive hysteresis at a sensed switch (vh = 0.1 V: no effect on a vertical gate edge)
    deck = N.elaborate(N.parse(pfc_body % ("Vg gc 0 PULSE(0 1 0 0 0 5u 10u)", " vh=0.1")))
    # ngspice aborts on the zero-rise pulse at the sensed switch (timestep too small): 10 ps edges centred on the
    # switching instants k 10 us and k 10 us + 5 us (the half-level crossings), no hysteresis
    ng = N.elaborate(N.parse(pfc_body % ("Vg gc 0 PULSE(0 1 {10u-5p} 10p 10p {5u-10p} 10u)", "")))
    yield Case("general", "g2-pfc-boost", deck, "v(out)", {}, pfc, points=4096, ng_deck=ng,
               readouts={f"d{j}.i": f"d{j}.i + leakd{j}.i" for j in range(1, 6)})

    # 4 POP with an aperiodic PWL source held at its orbit-start value (SIMPLIS POP semantics, aperiodic='hold');
    # closed form: the switched RC with 5 V; ngspice / PLECS get the held source as DC 5 V (no hold semantics there)
    T4, D4, R4, C4, Rl4 = 10e-6, 0.5, 10.0, 1e-6, 100.0

    def held_pwl():
        c = P.Circuit("g2 held pwl")
        c.V("v1", "a", "0", P.PWL([0.0, 1e-3], [5.0, 8.0]))
        c.SW("s1", "a", "x", 0.0, P.INF, gate="g")
        c.R("r1", "x", "out", R4)
        c.C("c1", "out", "0", C4)
        c.R("rl", "out", "0", Rl4)
        sim = P.Simulator(c, T4, gates=P.pwm(T4, D4, hi="g", lo=None))
        return sim.steady_state(tol=1e-12, origin=0, nsamp=400, aperiodic="hold")
    # closed form: on: tau_on = C R1 Rl / (R1 + Rl), target 5 Rl / (R1 + Rl); off: tau = C Rl, target 0
    ton, toff = D4 * T4, (1 - D4) * T4
    tau1, vinf, tau2 = C4 * R4 * Rl4 / (R4 + Rl4), 5.0 * Rl4 / (R4 + Rl4), C4 * Rl4
    a1, a2 = math.exp(-ton / tau1), math.exp(-toff / tau2)
    v0 = vinf * (1 - a1) * a2 / (1 - a1 * a2)
    v1 = vinf + (v0 - vinf) * a1
    avg = (vinf * ton + (v0 - vinf) * tau1 * (1 - a1) + v1 * tau2 * (1 - a2)) / T4
    body = ("S1 a x g sw\n.model sw SW(ron=0 roff=inf)\nR1 x out 10\nC1 out 0 1u\nRl out 0 100\n.period 10u\n"
            ".pwl_gates g (0 5u)\n.steady")
    # the deck says '.steady HOLD' (SIMPLIS POP semantics); SIMPLIS runs it as written, the ngspice and PLECS
    # writers give their periodic runs the held value themselves (sources.steady_view)
    deck = N.elaborate(N.parse("V1 a 0 PWL(0 5 1m 8)\n" + body + " HOLD"))
    yield Case("general", "g2-pop-held-pwl", deck, "v(out)", {("v(out)", "avg"): avg, ("c1.v", "end"): v0}, held_pwl)

    # 5 comparator against a triangle carrier: switch on while carrier > 0.3 V (crossings at 0.15 T, 0.85 T); a symmetric
    # hysteresis of 2 uV (the SIMPLIS writer needs a positive one) moves both crossings by 5e-11 s and keeps the on
    # fraction 0.7 exactly
    def carrier_pwm():
        c = P.Circuit("g2 triangle pwm")
        c.V("vtri", "car", "0", P.Triangle(0.0, 1.0, 100e-6))
        c.V("vc", "c", "0", 0.3)
        c.V("vs", "s", "0", 1.0)
        c.R("rs", "s", "x", 1e3)
        c.SW("s1", "x", "0", 1.0, 1e6, gate="g")
        sim = P.Simulator(c, 100e-6, gates={"g": 0})
        sim.add_trigger("on", "v(car) - v(c)", "g", 1, direction=1, const=-1e-6)     # SW vt = 0, vh = 2 uV
        sim.add_trigger("off", "v(car) - v(c)", "g", 0, direction=-1, const=1e-6)
        return sim.transient(300e-6, nsamp=400)
    on, off = 1.0 / 1001.0, 1e6 / 1.001e6
    deck = N.elaborate(N.parse("Vtri car 0 PULSE(0 1 0 50u 50u 0 100u)\nVc c 0 0.3\nVs s 0 1\nRs s x 1k\n"
                               "S1 x 0 car c swc\n.model swc SW(ron=1 roff=1e6 vt=0 vh=2u)\n.tran 300u"))
    yield Case("general", "g2-triangle-pwm", deck, "v(x)", {("v(x)", "avg"): 0.7 * on + 0.3 * off}, carrier_pwm)

    # 6 capacitor directly across a sine source: i_C = C dv/dt (a constraint with generator columns)
    def cap_sine():
        c = P.Circuit("g2 cap across sine")
        c.V("v1", "a", "0", P.Sine(1.0, 1e3))
        c.C("c1", "a", "0", 1e-6)
        c.R("r1", "a", "0", 100.0)
        return P.Simulator(c, 1e-3).transient(2e-3, nsamp=400)
    w = 2 * math.pi * 1e3
    deck = N.elaborate(N.parse("V1 a 0 SIN(0 1 1k)\nC1 a 0 1u\nR1 a 0 100\n.tran 2m"))
    yield Case("general", "g2-cap-across-sine", deck, "c1.i",
               {("c1.i", "max"): 1e-6 * w, ("c1.i", "min"): -1e-6 * w, ("c1.i", "rms"): 1e-6 * w / math.sqrt(2),
                ("v(a)", "rms"): 1 / math.sqrt(2)}, cap_sine, names=("c1.i", "v(a)", "c1.v"))
