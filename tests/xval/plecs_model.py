"""PLECS Standalone model text from a flattened pwlx.netlist Deck.

Every element maps to a native PLECS electrical component with the same branch law:
R / L / C, DC / sine / PWL / pulse sources, controlled sources (signal-driven sources fed by an
ammeter or voltmeter), coupled inductors (full symmetric matrix), ideal transformers, diodes
(Ron, Vf), gate-driven and voltage/current-sensed switches (MOSFET, Relay with hysteresis),
saturable C (odd q(v); any other q(v) as a Variable Capacitor fed its differential capacitance) and L
(symmetric flux(i)), the clamped integrator (Integrator with limits) and the rate limiter (Rate Limiter). A finite
OFF resistance becomes a parallel leakage resistor; the switched branch then gets Ron' = Ron/(1-Ron/Roff) and
Vf' = Vf/(1-Ron/Roff), so the total branch characteristic max((v-Vf)/Ron, v/Roff) is unchanged. The charge-state
diode (reverse recovery) is a gated switch, its forward source and a charge Integrator (_Schematic.charge_diode).
A capacitor in a loop with DC voltage sources is moved, with its law offset by the source voltages, to the
source group's reference node (source_loops): the same node voltages and element currents, no capacitor loop through
a source (PLECS's state-space form has none); the source current readouts add the moved capacitors' currents back.  A
capacitor straight across a path of sources with a SIN / PWL / PULSE law is removed and its current C(v) dV/dt is a
signal (_Schematic.source_derivative).
Laws without PLECS components of the same equations raise UnsupportedModel.
"""
from collections import defaultdict
import json
import math
import re


class UnsupportedModel(ValueError):
    """The deck uses a law with no PLECS component of the same equations."""


SETTINGS = dict(solver="radau", reltol=1e-10, abstol=-1., turn_on=0., zc_step=1e-9)
SLEW_START = 1e-14      # (tol) instant (fraction of the span) at which a rate limiter's input switches from its IC to
                        # the control: the output error is at most rate x that instant


def _number(value):
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return repr(float(value))


def _value(value):
    return json.dumps(str(value), ensure_ascii=False)


def _ident(text):
    return re.sub(r"[^A-Za-z0-9_]", "_", text)


class _Schematic:
    def __init__(self):
        self.parts = []
        self.names = set()
        self.nets = defaultdict(list)
        self.signals = defaultdict(list)
        self.outputs = []
        self.voltages = {}
        self.current_signals = {}
        self.charge_signals = {}       # charge-state diode name -> its stored-charge signal
        self.reset_ports = []          # (bit, Integrator part) of the RESET cards
        self.span = None               # simulation span (s), set by build_model
        self.open_nodes = set()        # nodes of branches written as open on purpose (an infinite resistance)

    def _name(self, stem):
        base = _ident(stem) or "part"
        name, k = base, 1
        while name.lower() in self.names:
            k += 1
            name = f"{base}_{k}"
        self.names.add(name.lower())
        return name

    def part(self, kind, *, name=None, direction="down", params=None, frame=None):
        index = len(self.parts)
        name = self._name(name or f"aux{index+1}")
        lines = [
            "    Component {", f"      Type          {kind}", f'      Name          "{name}"',
            "      Show          on", f"      Position      [{150 + index * 185}, 900]",
            f"      Direction     {direction}", "      Flipped       off",
            "      LabelPosition south",
        ]
        if frame:
            lines.append(f"      Frame         {frame}")
        for key, value in (params or {}).items():
            lines += ["      Parameter {", f'        Variable      "{key}"', f"        Value         {_value(value)}",
                      "        Show          off", "      }"]
        lines.append("    }")
        self.parts.append("\n".join(lines))
        return name

    def branch(self, kind, p, n, *, name=None, params=None, direction="down"):
        return self.multiport(kind, (p, n), name=name, params=params, direction=direction)

    def multiport(self, kind, nodes, *, name=None, params=None, direction="down"):
        part = self.part(kind, name=name, params=params, direction=direction)
        for index, node in enumerate(nodes, 1):
            self.nets[node].append((part, index))
        return part

    def control(self, part, source):
        self.signals[source].append((part, 3))

    def voltage(self, p, n):
        key = (p, n)
        if key not in self.voltages:
            self.voltages[key] = self.branch("Voltmeter", p, n, direction="up"), 3
        return self.voltages[key]

    def output(self, source, label):
        output = self.part("Output", direction="right", params={"Index": len(self.outputs)+1, "Width": -1})
        self.signals[source].append((output, 1))
        self.outputs.append(label)

    def signal_script(self, code, *, declarations="", sampled=False, first_tick=None):
        dummy = self.constant(0.)
        params = {
            "NumInputs": 1, "NumOutputs": 1, "NumContStates": 0, "NumDiscStates": 0,
            "NumZCSignals": 0, "DirectFeedthrough": 1, "Ts": "[0,0;-2,0]" if sampled else 0,
            "LangStandard": 2, "GnuExtensions": 1, "RuntimeCheck": 2,
            "Declarations": declarations, "OutputFcn": code,
        }
        if first_tick is not None:
            params["StartFcn"] = f"NextSampleHit = {first_tick};"
        name = self.part("CScript", direction="right", params=params, frame="[-25, -15; 25, 15]")
        self.signals[dummy].append((name, 1))
        return name, 2

    def pwm_latch(self, guard, period, dmax):
        """Trailing-edge PWM latch of a closed loop: on at every clock edge k T, off when the guard signal
        crosses zero upward (a C-Script zero-crossing signal, so the solver locates the crossing) or at dmax T.
        This is the engine's schedule + directed trigger of pwlx.smallsignal.examples.buck_loop."""
        nl = chr(10)
        decl = nl.join(["#include <math.h>", "#include <float.h>",
                        f"static const double T = {_number(period)}, DMAX = {_number(dmax)};",
                        "static int on; static double k_last, g_prev;", ""])
        start = "on = 1; k_last = 0.; g_prev = -1.; NextSampleHit = DMAX * T;"
        code = nl.join(["double t = CurrentTime, g = InputSignal(0,0);",
                        "ZCSignal(0) = g;",
                        "if (IsMajorStep) {",
                        "  double k = floor(t / T + 1e-9), ph = t - k * T;",
                        "  if (k != k_last) { k_last = k; on = 1; g_prev = g; }",
                        "  if (ph >= DMAX * T * (1. - 1e-12)) on = 0;",
                        "  if (on && g_prev < 0. && g >= 0.) on = 0;",
                        "  g_prev = g;",
                        "  NextSampleHit = (ph < DMAX * T * (1. - 1e-12)) ? k * T + DMAX * T : (k + 1.) * T;",
                        "}",
                        "OutputSignal(0,0) = on;", ""])
        params = {"NumInputs": 1, "NumOutputs": 1, "NumContStates": 0, "NumDiscStates": 0, "NumZCSignals": 1,
                  "DirectFeedthrough": 1, "Ts": "[0,0;-2,0]", "LangStandard": 2, "GnuExtensions": 1,
                  "RuntimeCheck": 2, "Declarations": decl, "StartFcn": start, "OutputFcn": code}
        name = self.part("CScript", direction="right", params=params, frame="[-25, -15; 25, 15]")
        self.signals[guard].append((name, 1))
        return name, 2

    def weighted_sum(self, terms, constant=0.):
        """sum of gain x signal plus a constant (Gain, Constant and Sum blocks)"""
        signals = [self.gain(sig, g) for sig, g in terms if g]
        if constant or not signals:
            signals.append(self.constant(constant))
        return self._sum(signals)

    def constant(self, value):
        return self.part("Constant", direction="right", params={"Value": _number(value), "DataType": 10},
                         frame="[-25, -10; 25, 10]"), 1

    def gain(self, source, gain):
        if gain == 1.:
            return source
        result = self.part("Gain", direction="right", params={"K": _number(gain)})
        self.signals[source].append((result, 1))
        return result, 2

    def pulse(self, period, begin, end, high=1., low=0.):
        return self.part("PulseGenerator", direction="right",
                         params={"Hi": _number(high), "Lo": _number(low), "f": _number(1/period),
                                 "DutyCycle": _number((end-begin)/period), "Delay": _number(begin),
                                 "DataType": 10}), 1

    def clock(self, timing, period):
        """0/1 gate signal; PulseGenerator edges are scheduled (sampled) events."""
        if len(timing) == 2 and timing[0][0] == 0 and timing[1][1] == period:
            return self.pulse(period, timing[0][1], timing[1][0], 0., 1.)
        clocks = [self.pulse(period, begin, end) for begin, end in timing]
        if len(clocks) == 1:
            return clocks[0]
        result = self.part("Sum", direction="right", params={"IconShape": 2,
                           "Inputs": "+" * len(clocks), "DataType": 10})
        for index, signal in enumerate(clocks, 2):
            self.signals[signal].append((result, index))
        return result, 1

    def edge_clock(self, edges, initial):
        """0/1 gate signal toggling at the listed absolute times (scheduled events, exact edge times)."""
        declarations = ("#include <float.h>\nstatic const double E[] = {" +
                        ",\n".join(",".join(_number(x) for x in edges[j:j+16]) for j in range(0, len(edges), 16))
                        + "};\n")
        code = ("unsigned int l = 0, r = sizeof(E)/sizeof(E[0]);\n"
                "while (l < r) { unsigned int m = l + (r-l)/2; if (E[m] <= CurrentTime) l = m+1; else r = m; }\n"
                f"OutputSignal(0,0) = (l & 1) ? {1-int(initial)} : {int(initial)};\n"
                "if (IsMajorStep) NextSampleHit = l < sizeof(E)/sizeof(E[0]) ? E[l] : DBL_MAX;\n")
        return self.signal_script(code, declarations=declarations, sampled=True, first_tick=_number(edges[0]))

    def switched_branch(self, p, n, params, initial, name):
        ron, roff = params["ron"], params["roff"]
        if ron > roff:
            raise UnsupportedModel(f"{name}: switch ON resistance exceeds OFF resistance")
        if ron == roff:
            if math.isfinite(ron):
                self.resistor(p, n, ron, name)
            else:
                self.open_nodes.update((p, n))
            return None
        if math.isfinite(roff):
            self.branch("Resistor", p, n, name=name+"_roff", params={"R": _number(roff)})
            ron = ron/(1.-ron/roff)
        return self.branch("Mosfet", p, n, name=name, params={"Ron": _number(ron), "s_init": initial},
                           direction="up")

    def charge_branch(self, p, n, values, v0, name):
        """PWL capacitor q(v) (CQ) whose law is not odd (the Saturable Capacitor mirrors its table): a Variable
        Capacitor (state v, i = C dv/dt + v dC/dt) driven by [C_diff(v), 0], the differential capacitance dq/dv of
        the segment holding v(p, n) - PLECS's own saturable-capacitor form for a differential capacitance
        (comp/variablecapacitor, 'Saturable Capacitor Modeling').  C_diff comes from a C-Script on the voltmeter
        reading whose zero-crossing signals v - v_k make the solver locate every breakpoint; outside the table the
        end slopes continue, as in the engine.  The capacitor's voltage is a native state, so the element may sit in
        capacitor-only loops (PLECS reduces the dependent states); a loop through a voltage source is placed by
        source_loops, as for linear capacitors."""
        vv, qq = (list(a) for a in zip(*sorted(zip(values[::2], values[1::2]))))
        slopes = [(qq[k + 1] - qq[k]) / (vv[k + 1] - vv[k]) for k in range(len(vv) - 1)]
        cap = self.branch("VarCapacitor", p, n, name=name, params={"v_init": _number(v0)})
        inner = vv[1:-1]
        nl = chr(10)
        decl = nl.join([f"static const double X[] = {{{', '.join(map(_number, inner or [0.]))}}};",
                        f"static const double S[] = {{{', '.join(map(_number, slopes))}}};",
                        f"#define NX {len(inner)}", ""])
        code = nl.join(["double v = InputSignal(0,0);", "int k = 0;",
                        "while (k < NX && v >= X[k]) k++;",
                        "OutputSignal(0,0) = S[k];", "OutputSignal(0,1) = 0.;",
                        "for (int j = 0; j < NX; j++) ZCSignal(j) = v - X[j];", ""])
        params = {"NumInputs": 1, "NumOutputs": 2, "NumContStates": 0, "NumDiscStates": 0,
                  "NumZCSignals": len(inner), "DirectFeedthrough": 1, "Ts": 0, "LangStandard": 2,
                  "GnuExtensions": 1, "RuntimeCheck": 2, "Declarations": decl, "OutputFcn": code}
        script = self.part("CScript", name=name + "_c", direction="right", params=params,
                           frame="[-25, -15; 25, 15]")
        self.signals[self.voltage(p, n)].append((script, 1))
        self.control(cap, (script, 2))
        return cap

    def slope_signal(self, values, measured, name):
        """dq/dv of a PWL charge table (end slopes continued) at the measured voltage: a C-Script whose zero-crossing
        signals v - v_k locate the breakpoints"""
        vv, qq = (list(a) for a in zip(*sorted(zip(values[::2], values[1::2]))))
        slopes = [(qq[k + 1] - qq[k]) / (vv[k + 1] - vv[k]) for k in range(len(vv) - 1)]
        inner = vv[1:-1]
        nl = chr(10)
        decl = nl.join([f"static const double X[] = {{{', '.join(map(_number, inner or [0.]))}}};",
                        f"static const double S[] = {{{', '.join(map(_number, slopes))}}};",
                        f"#define NX {len(inner)}", ""])
        code = nl.join(["double v = InputSignal(0,0);", "int k = 0;", "while (k < NX && v >= X[k]) k++;",
                        "OutputSignal(0,0) = S[k];", "for (int j = 0; j < NX; j++) ZCSignal(j) = v - X[j];", ""])
        params = {"NumInputs": 1, "NumOutputs": 1, "NumContStates": 0, "NumDiscStates": 0,
                  "NumZCSignals": len(inner), "DirectFeedthrough": 1, "Ts": 0, "LangStandard": 2,
                  "GnuExtensions": 1, "RuntimeCheck": 2, "Declarations": decl, "OutputFcn": code}
        script = self.part("CScript", name=name, direction="right", params=params, frame="[-25, -15; 25, 15]")
        self.signals[measured].append((script, 1))
        return script, 2

    def sine_derivative(self, device, steady):
        """dV/dt of a SIN card (the law of source(): offset + level exp(-damping u) sin(w u + phase), u = t - delay,
        held before the delay) in closed form"""
        offset, level, frequency, delay, damping, phase = (*device.values, 0., 0., 0.)[:6]
        w, phase = math.tau * frequency, math.radians(phase)
        if steady and delay:
            phase, delay = phase - w * delay, 0.
        code = (f"double u = CurrentTime - ({delay:.17g});\n"
                f"OutputSignal(0,0) = u < 0. ? 0. : {level:.17g} * exp(-({damping:.17g})*u)"
                f" * ({w:.17g} * cos({w:.17g}*u + ({phase:.17g})) - ({damping:.17g}) * sin({w:.17g}*u + ({phase:.17g})));")
        return self.signal_script(code, declarations="#include <math.h>")

    def source_derivative(self, device, steady):
        """dV/dt of a DC, SIN, PWL or PULSE card: closed form for SIN, for the tables (pwlx.netlist.sources law) the
        piecewise-constant slope of each segment as a table with jumps at the corners (table_script); a source jump
        (equal times, a zero-time edge, a cycle that does not close) has no derivative: UnsupportedModel"""
        from pwlx.netlist.ngspice import _jump_table
        from pwlx.netlist.sources import pwl_parts
        if device.form == "dc":
            return self.constant(0.)
        if device.form == "sin":
            return self.sine_derivative(device, steady)

        def slopes(points, what):
            out = []
            for (t0, v0), (t1, v1) in zip(points, points[1:]):
                if t1 == t0:
                    if v1 != v0:
                        raise UnsupportedModel(f"{device.name}: {what} jumps at t = {t0:g} (an impulse current in "
                                               "the capacitor across it)")
                    continue
                s = (v1 - v0) / (t1 - t0)
                out += [(t0, s), (t1, s)]
            return out
        if device.form == "pwl" and pwl_parts(device)[2] is None:
            times, values, _, delay = pwl_parts(device)
            table = slopes([(t + delay, v) for t, v in zip(times, values)], "the source")
            if not table:
                return self.constant(0.)
            return self.table_script([], [(table[0][0], 0.)] + table + [(table[-1][0], 0.)], 0., None)
        if device.form in ("pwl", "pulse"):
            prefix, cycle, start, per = _jump_table(device, steady)
            if cycle[-1][1] != cycle[0][1]:
                raise UnsupportedModel(f"{device.name}: the source cycle jumps from {cycle[-1][1]:g} to "
                                       f"{cycle[0][1]:g} at its period boundary (an impulse current in the "
                                       "capacitor across it)")
            head = slopes(list(prefix) + [(start, cycle[0][1])], "the source") if prefix else []
            if head:
                head = [(head[0][0], 0.)] + head
            body = slopes(cycle, "the source")
            return self.table_script(head, body, start, per)
        raise UnsupportedModel(f"{device.name}: no derivative signal of a {device.form!r} source")

    def charge_diode(self, p, n, params, name):
        """Charge-state diode (pwlsim D with tau): on, v = vf + ron i in both current directions, while its stored
        charge q > 0 or v > vf; off, i = v / roff; q' = i - q / tau while on, q = 0 while off, so the diode turns
        off when q reaches zero (reverse recovery).  PLECS's Diode with Reverse Recovery is a different
        (behavioural, Lrr-probe) law, so the diode is built from components with these equations: Ammeter p -> m,
        MOSFET (bidirectional switch, Ron') m -> k in series with a DC source Vf' k -> n, Roff from m to n
        (Ron' = Ron / (1 - Ron/Roff), Vf' = Vf / (1 - Ron/Roff): the on-state total is (v - vf) / ron, turn-on at
        v = vf', where it meets v / roff); q is an Integrator (x0 = the initial charge) of gate x (i - q / tau);
        gate = (q > 0) or (v > vf'), two Comparators (zero crossings located by the solver) and an OR."""
        ron, roff, vf, tau = params["ron"], params["roff"], params["vf"], params["tau"]
        q0 = float(params.get("ic", 0.))
        if not 0. < ron < roff:
            raise UnsupportedModel(f"{name}: charge-state diode needs 0 < ron < roff")
        mid, inner = f"@cdiode:{name}", f"@cdiode_vf:{name}"
        meter = self.branch("Ammeter", p, mid, name=name + "_i", direction="up"), 3
        if math.isfinite(roff):
            self.branch("Resistor", mid, n, name=name + "_roff", params={"R": _number(roff)})
            ron, vf = ron / (1. - ron / roff), vf / (1. - ron / roff)
        switch = self.branch("Mosfet", mid, inner, name=name, direction="up",
                             params={"Ron": _number(ron), "s_init": int(q0 > 0.)})
        self.branch("DCVoltageSource", inner, n, name=name + "_vf", params={"V": _number(vf)})
        integ = self.part("Integrator", direction="right", params={
            "ExternalReset": 1, "InitialConditionSource": 1, "x0": _number(q0),
            "ShowStatePort": 1, "EnableWrapping": 1, "UpperLimit": "inf", "LowerLimit": "-inf"})
        charge = integ, 2
        stored = self.part("Comparator", direction="right")
        self.signals[charge].append((stored, 1))
        self.signals[self.constant(0.)].append((stored, 2))
        forward = self.part("Comparator", direction="right")
        self.signals[self.voltage(p, n)].append((forward, 1))
        self.signals[self.constant(vf)].append((forward, 2))
        gate = self.part("LogicalOperator", direction="right", params={"Operator": 2, "Inputs": 2})
        self.signals[(stored, 3)].append((gate, 2))
        self.signals[(forward, 3)].append((gate, 3))
        self.control(switch, (gate, 1))
        level = self.part("Gain", direction="right", params={"K": "1"})
        self.signals[(gate, 1)].append((level, 1))
        product = self.part("Product", direction="right", params={"IconShape": 2, "Inputs": "**", "DataType": 10})
        self.signals[(level, 2)].append((product, 2))
        self.signals[self.weighted_sum([(meter, 1.), (charge, -1. / tau)])].append((product, 3))
        self.signals[(product, 1)].append((integ, 1))
        self.charge_signals[name] = charge
        return switch

    def resistor(self, p, n, value, name):
        if value == 0.:
            self.branch("DCVoltageSource", p, n, name=name, params={"V": "0"})
        else:
            self.branch("Resistor", p, n, name=name, params={"R": _number(value)})

    def relay(self, measurable, params, current=False):
        center = params.get("it" if current else "vt", 0.)
        half = params.get("ih" if current else "vh", 0.)
        name = self.part("Relay", direction="right", params={
            "OnSwitchValue": _number(center+half), "OffSwitchValue": _number(center-half),
            "OnOutputValue": 1, "OffOutputValue": 0, "InitialState": 1+int(params.get("init", 0)),
        })
        self.signals[measurable].append((name, 1))
        return name, 2

    def table_script(self, prefix, cycle, start, period):
        """Piecewise-linear source in time: prefix = absolute (t, v) points before 'start', then 'cycle' (local
        (tau, v) over [0, period], equal times = an instantaneous jump, the right value counts) repeating from
        'start' (period None: no repeat, the cycle's last value holds). Every corner is a scheduled sample hit,
        so the solver steps onto each corner and an instantaneous jump is exact."""
        rep = period is not None
        if prefix:
            # the start runs on to the first cycle value at 'start'
            prefix = list(prefix) + [(start, cycle[0][1])]
        declarations = ("#include <float.h>\n#include <math.h>\n"
                        "static const double PT[] = {" + ",".join(_number(t) for t, _ in prefix or [(0., 0.)]) + "};\n"
                        "static const double PV[] = {" + ",".join(_number(v) for _, v in prefix or [(0., 0.)]) + "};\n"
                        "static const double CT[] = {" + ",".join(_number(t) for t, _ in cycle) + "};\n"
                        "static const double CV[] = {" + ",".join(_number(v) for _, v in cycle) + "};\n"
                        f"static const int NP = {len(prefix)}, NC = {len(cycle)}, REP = {int(rep)};\n"
                        f"static const double S = {_number(start)}, P = {_number(period if rep else 1.)};\n"
                        "static double ev(const double *T, const double *V, int n, double x, double *next) {\n"
                        "  int j = 0; while (j < n && T[j] <= x) ++j;\n"
                        "  *next = j < n ? T[j] : DBL_MAX;\n"
                        "  if (!j) return V[0];\n  if (j == n) return V[n-1];\n"
                        "  if (T[j] == T[j-1]) return V[j];\n"
                        "  return V[j-1] + (x - T[j-1]) * (V[j] - V[j-1]) / (T[j] - T[j-1]);\n}\n")
        code = ("double t = CurrentTime, nx, y;\n"
                "if (t < S && NP) { y = ev(PT, PV, NP, t, &nx); if (nx > S) nx = S; }\n"
                "else if (t < S) { y = CV[0]; nx = S; }\n"
                "else if (!REP) { y = ev(CT, CV, NC, t - S, &nx); if (nx < DBL_MAX) nx += S; }\n"
                # the cycle index k with S + k P <= t < S + (k + 1) P as these sums round (a t on a cycle start
                # can divide to just below the integer); the next hit is the first corner after t, at the latest
                # the next cycle start
                "else { double k = floor((t - S) / P), u; int j;\n"
                "  while (S + (k + 1.) * P <= t) k += 1.;\n"
                "  while (k > 0. && S + k * P > t) k -= 1.;\n"
                "  u = t - (S + k * P); if (u < 0.) u = 0.;\n"
                "  y = ev(CT, CV, NC, u, &nx);\n"
                "  nx = S + (k + 1.) * P;\n"
                "  for (j = 0; j < NC; ++j) if (CT[j] < P && S + k * P + CT[j] > t) { nx = S + k * P + CT[j]; break; } }\n"
                "OutputSignal(0,0) = y;\n"
                "if (IsMajorStep) NextSampleHit = nx;\n")
        first = prefix[0][0] if prefix and prefix[0][0] > 0 else (start if start > 0 else
                (cycle[1][0] + start if len(cycle) > 1 else 0.))
        if first <= 0:
            first = start + (period or 1.) if rep else 1e300
        return self.signal_script(code, declarations=declarations, sampled=True, first_tick=_number(first))

    def formula_script(self, expression, kinks):
        """Continuous source y = expression(t) with scheduled sample hits at its kinks / jumps (delays)."""
        kinks = sorted(k for k in kinks if k > 0)
        declarations = "#include <float.h>\n#include <math.h>\n"
        if kinks:
            declarations += "static const double K[] = {" + ",".join(map(_number, kinks)) + "};\n"
            hit = ("{ unsigned int j = 0; while (j < sizeof(K)/sizeof(K[0]) && K[j] <= t) ++j;\n"
                   "  if (IsMajorStep) NextSampleHit = j < sizeof(K)/sizeof(K[0]) ? K[j] : DBL_MAX; }\n")
        else:
            hit = "if (IsMajorStep) NextSampleHit = DBL_MAX;\n"
        code = "double t = CurrentTime;\nOutputSignal(0,0) = " + expression + ";\n" + hit
        return self.signal_script(code, declarations=declarations, sampled=True,
                                  first_tick=_number(kinks[0]) if kinks else "DBL_MAX")

    def source(self, device, steady):
        """Signal of a time-domain source card: the netlist law of pwlx.netlist.sources (conventions in
        GRAMMAR.md), as native PLECS blocks where they have the same law and C-Script otherwise."""
        from pwlx.netlist.ngspice import _jump_table
        from pwlx.netlist.sources import pwl_parts
        a = device.values
        e = lambda x: f"({x:.17g})"
        if device.form == "dc":
            return self.constant(a[0] if a else 0.)
        if device.form == "sin":
            offset, level, frequency, delay, damping, phase = (*a, 0., 0., 0.)[:6]
            w, phase = math.tau * frequency, math.radians(phase)
            if steady and delay:
                # the established periodic wave (the delay only fixes the phase)
                phase, delay = phase - w * delay, 0.
            shape = (f"{offset:.17g} + {level:.17g} * exp(-({damping:.17g})*u)"
                     f" * sin({w:.17g}*u + ({phase:.17g}))")
            # SPICE: before the delay the source holds offset + level*sin(phase).
            prefix = f"double u = CurrentTime - ({delay:.17g});\nif (u < 0.) u = 0.;\n"
            return self.signal_script(prefix + f"OutputSignal(0,0) = {shape};", declarations="#include <math.h>")
        if device.form == "exp":
            v1, v2, td1, tau1, td2, tau2 = a
            expr = (f"(t < {e(td1)} ? {e(v1)} : {e(v1)} + ({e(v2-v1)})*(1.-exp(-(t-{e(td1)})/{e(tau1)}))"
                    f" + (t < {e(td2)} ? 0. : ({e(v1-v2)})*(1.-exp(-(t-{e(td2)})/{e(tau2)}))))")
            return self.formula_script(expr, [td1, td2])
        if device.form in ("sffm", "am"):
            if device.form == "sffm":
                vo, va, fc, mdi, fs, td, phm, phc = (*a, 0., 0., 0.)[:8]
                live = (f"{e(va)}*sin({e(math.tau*fc)}*u + {e(mdi)}*sin({e(math.tau*fs)}*u + {e(math.radians(phm))})"
                        f" + {e(math.radians(phc))})")
            else:
                vo, vmo, vma, fm, fc, td, phm, phc = (*a, 0., 0., 0.)[:8]
                live = (f"({e(vmo)} + {e(vma)}*sin({e(math.tau*fm)}*u + {e(math.radians(phm))}))"
                        f"*sin({e(math.tau*fc)}*u + {e(math.radians(phc))})")
            gate = "" if steady else f"t < {e(td)} ? 0. : "
            return self.formula_script(f"{e(vo)} + ({gate}({live.replace('u', f'(t-{e(td)})')}))",
                                       [] if steady else [td])
        if device.form == "pwl" and pwl_parts(device)[2] is None and pwl_parts(device)[3]:
            times, values, _, delay = pwl_parts(device)
            return self.table_script([], [(t, v) for t, v in zip(times, values)], delay, None)
        if device.form == "pwl" and pwl_parts(device)[2] is None:
            times, values = a[::2], a[1::2]
            declarations = ("static const double T[] = {" + ",".join(map(_number, times)) + "};\n"
                            "static const double V[] = {" + ",".join(map(_number, values)) + "};\n")
            code = (
                "double t = CurrentTime;\n"
                "unsigned int j = 0, n = sizeof(T)/sizeof(T[0]);\n"
                "while (j < n && t >= T[j]) ++j;\n"
                "if (!j) OutputSignal(0,0) = V[0];\n"
                "else if (j == n) OutputSignal(0,0) = V[n-1];\n"
                "else OutputSignal(0,0) = V[j-1] + (t - T[j-1]) * (V[j] - V[j-1]) / (T[j] - T[j-1]);\n"
                "if (IsMajorStep) NextSampleHit = j < n ? T[j] : DBL_MAX;\n"
            )
            first_tick = next((t for t in times if t > 0), None)
            return self.signal_script(code, declarations="#include <float.h>\n" + declarations, sampled=True,
                                      first_tick=_number(first_tick) if first_tick is not None else "DBL_MAX")
        if device.form in ("pwl", "pulse"):
            low, high, delay, rise, fall, width, period = a if device.form == "pulse" else (0,) * 7
            if device.form == "pulse" and not rise and not fall and not (
                    (delay + width > period or delay >= period) and not steady):
                # PulseGenerator is periodic in its phase delay (SPICE holds the low level before the delay;
                # the two agree unless the first pulse wraps past one period)
                return self.pulse(period, delay % period, delay % period + width, high, low)
            prefix, cycle, start, per = _jump_table(device, steady)
            return self.table_script(prefix, cycle, start, per)
        raise UnsupportedModel(f"{device.name}: source form {device.form!r}")

    def linear_signal(self, device, current_of):
        """constant + sum of gain x measurement of a linear (VALUE / POLY) card: Gain and Sum blocks."""
        from pwlx.netlist.sources import linear_terms
        const, vterms, iterms = linear_terms(device)
        signals = [self.gain(self.voltage(a, b), g) for (a, b), g in vterms if g]
        signals += [self.gain(current_of(r), g) for r, g in iterms if g]
        if const or not signals:
            signals.append(self.constant(const))
        return self._sum(signals)

    def _sum(self, signals):
        """chain of two-input Sum blocks (a Sum with four or more inputs drew terminals that PLECS 5.0 reported
        as 'unconnected terminals overlapped by other elements', element case value_g_dc)"""
        result = signals[0]
        for signal in signals[1:]:
            part = self.part("Sum", direction="right", params={"IconShape": 2, "Inputs": "++", "DataType": 10})
            self.signals[result].append((part, 2))
            self.signals[signal].append((part, 3))
            result = (part, 1)
        return result

    def block_signal(self, device, measured, reset=None, layer=None):
        """LAPLACE: a State Space block with the engine's own realisation (pwlsim.netlist.tf_realisation, the
        frequency-scaled controllable canonical form; PLECS comp/statespace has the same equations x' = Ax + Bu,
        y = Cx + Du); INTEG: Gain + Integrator with x0 = IC (PLECS comp/integrator); reset: the RESET card of the
        block (its bit is wired to the reset input by the caller, self.reset_ports)."""
        import numpy as np
        from pwlsim.netlist import tf_realisation
        from pwlx.netlist.sources import laplace_parts
        if device.form == "slew":
            # PLECS comp/ratelimiter (continuous) starts at its input: the input is IC + s (u - IC) with s a Step
            # from 0 to 1 at SLEW_START x span, so the output starts at IC and slews from there (error <= rate x
            # that instant)
            ic = float(dict(device.params).get("ic", 0.))
            rise, fall = device.values[:2]
            step = self.part("Step", direction="right", params={
                "Time": _number(SLEW_START * self.span), "Before": "0", "After": "1", "DataType": 10}), 1
            product = self.part("Product", direction="right", params={"IconShape": 2, "Inputs": "**", "DataType": 10})
            self.signals[self.weighted_sum([(measured, 1.)], -ic)].append((product, 2))
            self.signals[step].append((product, 3))
            start = self._sum([(product, 1), self.constant(ic)])
            limiter = self.part("RateLimiter", direction="right", params={
                "RisingRateLimit": _number(rise), "FallingRateLimit": _number(-fall), "SampleTimeMode": 1})
            self.signals[start].append((limiter, 1))
            return limiter, 2
        if device.form == "integ":
            p = dict(device.params)
            ic = float(p.get("ic", 0.))
            hi, lo = _number(p.get("hi", math.inf)), _number(p.get("lo", -math.inf))
            if reset is None:
                integ = self.part("Integrator", direction="right", params={
                    "ExternalReset": 1, "InitialConditionSource": 1, "x0": _number(ic),
                    "ShowStatePort": 1, "EnableWrapping": 1, "UpperLimit": hi, "LowerLimit": lo})
            else:
                from pwlx.netlist.discrete import reset_law
                _, _, value, edge = reset_law(reset)
                integ = self.part("Integrator", direction="right", params={
                    "ExternalReset": 1 + edge, "InitialConditionSource": 2,
                    "ShowStatePort": 1, "EnableWrapping": 1, "UpperLimit": "inf", "LowerLimit": "-inf"})
                inst = layer.instants(reset)
                if ic == value or layer.starts_with_reset(reset):
                    x0 = self.constant(value)
                else:
                    first = min(inst[1]) if min(inst[1]) > 0. else inst[0]
                    x0 = self.part("Step", direction="right", params={
                        "Time": _number(first / 2.), "Before": _number(ic), "After": _number(value), "DataType": 10}), 1
                self.signals[x0].append((integ, 4))
                self.reset_ports.append((reset.refs[0], integ))
            self.signals[self.gain(measured, device.values[0])].append((integ, 1))
            return integ, 2
        num, den = laplace_parts(device)
        num = np.trim_zeros(np.asarray(num, float), "f")
        A, B, C, D, _ = tf_realisation(num if num.size else np.zeros(1), np.trim_zeros(np.asarray(den, float), "f"))
        mat = lambda M: "[" + "; ".join(" ".join(_number(x) for x in row) for row in np.atleast_2d(M)) + "]"
        n = A.shape[0]
        params = {"A": mat(A) if n else "[]", "B": mat(B) if n else "[]", "C": mat(C) if n else "[]",
                  "D": mat(D), "X0": "[" + " ".join(["0"] * n) + "]" if n else "[]"}
        block = self.part("StateSpace", direction="right", params=params)
        self.signals[measured].append((block, 1))
        return block, 2

    @staticmethod
    def _connection(source, targets, kind):
        name, terminal = source
        lines = ["    Connection {", f"      Type          {kind}", f'      SrcComponent  "{name}"',
                 f"      SrcTerminal   {terminal}"]
        for to, index in targets:
            body = [f'      DstComponent  "{to}"', f"      DstTerminal   {index}"]
            if len(targets) > 1:
                lines += ["      Branch {", *("  "+entry for entry in body), "      }"]
            else:
                lines += body
        return "\n".join([*lines, "    }"])

    def emit(self, model_name, duration, settings):
        # PLECS refuses a terminal that nothing connects ('unconnected terminals'): a node left with one terminal
        # because a branch on it is open on purpose (an infinite resistance writes no component: e.g. a permanently
        # open switch with r_off = inf in series with an element) gets an ideal switch to ground held open by a
        # constant 0 gate: no current, the same network; any other node with one terminal is a writer error
        for node, terminals in list(self.nets.items()):
            if node != "0" and len(terminals) == 1:
                if node not in self.open_nodes:
                    raise UnsupportedModel(f"node {node!r}: one terminal ({terminals[0][0]}) and no open branch on it")
                part = self.branch("Mosfet", node, "0", name=f"open_{node}", params={"Ron": "1", "s_init": 0},
                                   direction="up")
                self.control(part, self.constant(0.))
        self.nets["0"].append((self.part("Ground", direction="up"), 1))
        s = settings
        lines = [
            "Plecs {", f'  Name          "{model_name}"', '  Version       "4.7"',
            '  CircuitModel  "ContStateSpace"', '  StartTime     "0"',
            f'  TimeSpan      "{duration:.17g}"', f'  Solver        "{s["solver"]}"',
            f'  RelTol        "{s["reltol"]:.17g}"', f'  AbsTol        "{s["abstol"]:.17g}"',
            '  Refine        "1"', '  InitialState  "1"', f'  ZCStepSize    "{s["zc_step"]:.17g}"',
            f'  TurnOnThreshold "{s["turn_on"]:.17g}"',
        ]
        for index in range(len(self.outputs)):
            lines += ["  Terminal {", "    Type          Output", f'    Index         "{index+1}"', "  }"]
        lines += [
            "  Schematic {", f"    Location      [0, 53; {700+len(self.parts)*185}, 1250]",
            "    ZoomFactor    1", "    SliderPosition [0, 0]", "    ShowBrowser   off",
            "    BrowserWidth  100", *self.parts,
        ]
        for terminals in self.nets.values():
            if len(terminals) < 2:
                continue
            lines.append(self._connection(terminals[0], terminals[1:], "Wire"))
        for source, targets in self.signals.items():
            lines.append(self._connection(source, targets, "Signal"))
        return "\n".join([*lines, "  }", "}", ""])


def source_loops(deck):
    """Capacitors that close a loop with a voltage source, and the exactly equivalent placement PLECS accepts.

    PLECS writes the physical network as x' = A x + B u with the capacitor voltages and inductor currents as states
    x and the sources as inputs u (PLECS manual, 'Physical Model Equations', error 'State/source dependency of
    components').  A loop of capacitors and voltage sources makes one capacitor voltage an algebraic function of the
    sources and the other states, which that form cannot hold, and PLECS refuses the model (its remedy 'eliminate
    the state component'); a loop of capacitors alone it reduces itself.  The same structure is the normal tree of
    the state-variable formulation (Bashkow; Bryant): voltage sources in the tree first, then capacitors; a link
    capacitor whose fundamental loop contains a source is dependent on that source.

    Elimination with DC sources: the nodes joined by voltage sources form a group whose node voltages differ by
    constants (the source values).  A capacitor terminal on a node m of such a group is moved to the group's
    representative r (ground if in the group): its branch voltage becomes v' = v - (pot(m) - pot(r)) with a
    constant offset, the law q(v) becomes q(v' + offset) (a linear capacitor keeps C, its initial voltage shifts),
    and its current is unchanged, so every node voltage and every element current is the same as in the original
    network.  Only the current of the sources on the path r -> m changes: they no longer carry the moved
    capacitor's current; the writer adds it back to their readouts (and to the controlled sources reading them).
    After the move every capacitor of the group ends on r, so no capacitor loop passes through a source: the loops
    left are capacitor-only (PLECS reduces them).  A capacitor with both terminals in one group holds a constant
    voltage and carries no current: it is removed (its voltage readout stays at the original nodes, its current
    readout is 0).  Groups are normalised only where a capacitor loop passes through them (repeated until none
    does), so a deck without such a loop is written unchanged.  A capacitor straight across a path of sources that
    includes SIN / PWL / PULSE sources holds V(t) = constant + sum of those sources: it is removed as well and its
    current C(v) dV/dt (the SIN derivative in closed form, the piecewise-constant slope of a table) becomes its
    readout and the sources' correction (a source jump would be an impulse current: refused).  A capacitor
    that would have to move by a time-varying offset (a loop with other capacitors through such a source), or a
    loop through a controlled source or another time-varying waveform: UnsupportedModel names it.

    Returns dict(moves={cap: (p, n, offset)}, removed={cap}, varying={removed cap: {time-varying source: coeff}},
    corrections={source: [(cap, sign)]}): a moved capacitor is written between p and n with law q(v' + offset); a
    removed capacitor's voltage is constant + sum coeff x V_s(t); source.i(original) = source.i(written) + sum
    sign x cap.i."""
    from pwlx.netlist.discrete import function_of
    branches = []                               # (name, p, n, value or None for a time-varying source)
    for d in deck.elements:
        p = dict(d.params)
        if d.kind == "v":
            branches.append((d.name, *d.nodes[:2], (d.values[0] if d.values else 0.) if d.form == "dc" else None))
        elif d.kind == "r" and d.values and d.values[0] == 0.:
            branches.append((d.name, *d.nodes[:2], 0.))
        elif d.kind in ("e", "h"):
            branches.append((d.name, *d.nodes[:2], None))
        elif d.kind == "a" and function_of(d) == "lsrc" and not p.get("rout", 0.):
            branches.append((d.name, *d.nodes[:2], None))
    caps = [(d.name, *d.nodes[:2]) for d in deck.elements if d.kind in ("c", "cq")]
    derivable = {d.name for d in deck.elements if d.kind == "v" and d.form in ("dc", "sin", "pwl", "pulse")}
    empty = dict(moves={}, removed=set(), varying={}, corrections={})
    if not branches or not caps:
        return empty
    # groups of nodes joined by voltage sources, each with a spanning tree of source edges
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    tree = defaultdict(list)                    # node -> [(neighbour, branch)] of the source spanning forest
    for b in branches:
        _, p, n, _ = b
        if p == n or find(p) == find(n):
            continue                            # a loop of voltage sources: not a state question
        parent[find(p)] = find(n)
        tree[p].append((n, b))
        tree[n].append((p, b))
    groups = defaultdict(set)
    for node in list(parent):
        groups[find(node)].add(node)
    groups = {g: nodes for g, nodes in groups.items() if len(nodes) > 1}
    if not groups:
        return empty
    attached = defaultdict(int)
    for _, p, n in caps:
        attached[p] += 1
        attached[n] += 1
    rep = {g: ("0" if "0" in nodes else max(sorted(nodes), key=lambda m: attached[m])) for g, nodes in groups.items()}

    def walk(g):
        """potential pot(m) = v(m) - v(rep) = constant + sum coeff x V_s(t) over the time-varying sources s, as
        (constant, {s: coeff}), and the source path rep -> m as [(branch, from, to)]"""
        pot, path, todo = {rep[g]: (0., {})}, {rep[g]: []}, [rep[g]]
        while todo:
            u = todo.pop()
            for w, b in tree[u]:
                if w in pot:
                    continue
                name, p, n, value = b
                sign = 1. if w == p else -1.
                const, var = pot[u][0], dict(pot[u][1])
                if value is None:
                    var[name] = var.get(name, 0.) + sign
                else:
                    const += sign * value
                pot[w] = (const, var)
                path[w] = path[u] + [(b, u, w)]
                todo.append(w)
        return pot, path

    def placed(normal):
        return {m: rep[find(m)] for g in normal for m in groups[g]}

    def loop_groups(normal):
        """groups whose source edges lie on the fundamental loop of a link capacitor (normal tree: the source edges
        of the groups not yet normalised first, then the capacitors as placed)"""
        where = placed(normal)
        up, adj = {}, defaultdict(list)

        def top(x):
            up.setdefault(x, x)
            while up[x] != x:
                up[x] = up[up[x]]
                x = up[x]
            return x
        for b in branches:
            _, p, n, _ = b
            if find(p) in normal or p == n or top(p) == top(n):
                continue
            up[top(p)] = top(n)
            adj[p].append((n, b))
            adj[n].append((p, b))
        hit = set()
        for name, p, n in caps:
            p, n = where.get(p, p), where.get(n, n)
            if p == n:
                continue
            if top(p) != top(n):
                up[top(p)] = top(n)
                adj[p].append((n, None))
                adj[n].append((p, None))
                continue
            seen, todo = {p: None}, [p]         # the tree path p -> n
            while todo and n not in seen:
                u = todo.pop()
                for w, b in adj[u]:
                    if w not in seen:
                        seen[w] = (u, b)
                        todo.append(w)
            u = n
            while seen[u] is not None:
                u, b = seen[u]
                if b is not None:
                    hit.add(find(b[1]))
        return hit
    normal = set()
    while True:
        more = loop_groups(normal) - normal
        if not more:
            break
        normal |= more
    if not normal:
        return empty
    pots, paths = {}, {}
    for g in normal:
        pot, path = walk(g)
        pots.update(pot)
        paths.update(path)
    where = placed(normal)
    plan = dict(moves={}, removed=set(), varying={}, corrections=defaultdict(list))
    for name, p, n in caps:
        if p not in where and n not in where:
            continue
        p2, n2 = where.get(p, p), where.get(n, n)
        if (p2, n2) == (p, n):
            continue
        (cp, vp), (cn, vn) = pots.get(p, (0., {})), pots.get(n, (0., {}))
        var = {s: vp.get(s, 0.) - vn.get(s, 0.) for s in sorted({*vp, *vn})}
        var = {s: c for s, c in var.items() if c}
        if var and any(s not in derivable for s in var):
            raise UnsupportedModel(f"{name}: capacitor loop through the voltage source(s) "
                                   f"{', '.join(s for s in var if s not in derivable)} (controlled by the network, "
                                   "or a waveform other than DC / SIN / PWL / PULSE): its current C dV/dt is the "
                                   "derivative of a network quantity, which PLECS has no signal for, and its "
                                   "documented remedies (eliminate the state; a series resistance) are not exact")
        if p2 == n2:
            plan["removed"].add(name)          # a constant voltage carries no current; V(t) carries C(v) dV/dt
            if not var:
                continue
            plan["varying"][name] = var
        elif var:
            raise UnsupportedModel(f"{name}: capacitor in a loop with a capacitor and the time-varying source(s) "
                                   f"{', '.join(var)}: the moved capacitor's offset would vary in time")
        else:
            plan["moves"][name] = (p2, n2, cp - cn)
        for node, flow in ((p, 1.), (n, -1.)):
            if node not in where:
                continue
            for (source, a, b, _), u, w in paths[node]:     # the cap's current now flows r -> node outside the
                plan["corrections"][source].append((name, flow * (1. if (u, w) == (a, b) else -1.)))   # sources
    plan["corrections"] = dict(plan["corrections"])
    return plan


def odd_curve(values):
    """Positive half (with the origin) of a piecewise-linear table whose law (end slopes continued, as the engine's)
    is odd, f(-x) = -f(x), else None.  A table with points on one side only is odd only when it is a straight line:
    the engine continues its first slope through the origin, a mirrored table would bend at the mirrored points."""
    pts = sorted(zip(values[::2], values[1::2]))
    pos = [(x, y) for x, y in pts if x > 0]
    neg = sorted((-x, -y) for x, y in pts if x < 0)
    zero = [(x, y) for x, y in pts if x == 0]
    if any(y != 0 for _, y in zero) or not pos:
        return None
    if neg != pos:
        slopes = {y / x for x, y in pos + neg}
        if neg or len(slopes) != 1:
            return None
    pos = [(0., 0.)] + pos
    return [x for x, _ in pos], [y for _, y in pos]


def parse_probe(probe, elements):
    """Map a readout name to ('v', p, n) or ('i', element)."""
    match = re.fullmatch(r"v\(([^,]+)(?:,([^,]+))?\)", probe, re.I)
    if match:
        return "v", match[1], match[2] or "0"
    name, sep, kind = probe.rpartition(".")
    winding = re.fullmatch(r"(.+)\.w([0-9]+)", name, re.I)
    if winding and kind in ("v", "i"):
        device = elements.get(winding[1].lower())
        index = int(winding[2])
        if device is None or device.kind != "xf" or index >= len(device.values):
            raise UnsupportedModel(f"unmapped readout {probe!r}")
        if kind == "i":
            return "i", f"{device.name}.w{index}"
        return "v", *device.nodes[2*index:2*index+2]
    device = elements.get(name.lower()) if sep else None
    if device is None:
        raise UnsupportedModel(f"unmapped readout {probe!r}")
    if kind == "q" and device.kind == "cq":
        return "v", *device.nodes[:2]
    if kind == "q" and device.kind == "d" and "tau" in dict(device.params):
        return "q", device.name
    if kind not in ("v", "i"):
        raise UnsupportedModel(f"readout {probe!r} has no PLECS equivalent")
    if len(device.nodes) != 2 and device.kind not in ("e", "f", "g", "h", "s"):
        raise UnsupportedModel(f"unmapped multi-terminal readout {probe!r}")
    return (kind, device.name) if kind == "i" else (kind, *device.nodes[:2])


def build_model(deck, model_name, probes, *, duration, settings=None, replace_parts=None, gate_signals=None,
                gate_control=None, extra_currents=()):
    """Return (.plecs text, output labels in RPC order).

    replace_parts maps an element name to (PLECS type, params) for a native component with
    the same terminal law (used for the saturable inductor of the device group); gate_signals maps a
    gate name to (absolute toggle times, initial state) for non-periodic (modulated) gates; gate_control =
    (gates {name: initial state}, build(graph) -> {gate: signal}) drives those gates from a signal network
    built after the circuit (a closed control loop); extra_currents: elements that get an ammeter."""
    from pwlx.netlist.timing import gate_intervals
    settings = dict(SETTINGS, **(settings or {}))
    replace_parts = {k.lower(): v for k, v in (replace_parts or {}).items()}
    from pwlx.netlist.discrete import check_export, function_of
    from . import plecs_discrete
    layer = check_export(deck, "PLECS", plecs_discrete.refusal)
    elements = {d.name.lower(): d for d in deck.elements}
    if not duration or not math.isfinite(duration) or duration <= 0:
        raise UnsupportedModel("an explicit positive simulation span is required")
    steady = deck.analysis is not None and deck.analysis.kind == "steady"
    if steady:
        from pwlx.netlist.sources import steady_view
        deck = steady_view(deck)
    probes = tuple(probes)
    requested = [(label, parse_probe(label, elements)) for label in probes]
    currents = {entry[1] for _, entry in requested if entry[0] == "i"}
    currents.update(r for d in deck.elements if d.kind in ("f", "h", "w") or d.form == "linear" for r in d.refs)
    currents.update(extra_currents)
    currents.update(d.refs[0] for d in layer.devices if function_of(d) == "icomp")
    loops = source_loops(deck)
    sources = {d.name: d for d in deck.elements if d.kind == "v"}
    corrections = {s: terms for s, terms in loops["corrections"].items() if s in currents}
    currents.update(cap for terms in corrections.values() for cap, _ in terms)
    controlled_gates, controlled_parts = (gate_control[0] if gate_control else {}), []
    graph = _Schematic()
    graph.span = duration
    gates = gate_intervals(deck.gates, deck.period) if deck.period and deck.gates else deck.gates
    pending, sensed, logic_parts = [], [], []
    resets = layer.resets() if layer else {}
    coupled = {name.lower() for d in deck.elements if d.kind == "k" for name in d.refs}

    def measure_branch(nodes, name, identity):
        p, n = nodes
        if name in currents:
            mid = f"@meter:{identity}"
            graph.current_signals[name] = graph.branch("Ammeter", p, mid, name="Am_"+name, direction="up"), 3
            p = mid
        return p, n

    for index, device in enumerate(deck.elements):
        values, kind, params, name = device.values, device.kind, dict(device.params), device.name
        if kind == "k":
            group = [elements[r.lower()] for r in device.refs]
            n = len(group)
            windings = tuple(node for j, w in enumerate(group)
                             for node in measure_branch(w.nodes, w.name, f"{index}/{j}"))
            rows = [" ".join(map(_number, values[j*n:(j+1)*n])) for j in range(n)]
            initial = " ".join(_number(dict(w.params).get("ic", 0.)) for w in group)
            graph.multiport("MutInductor", windings, name=name,
                            params={"Windings": n, "L": "["+"; ".join(rows)+"]", "i_init": f"[{initial}]"})
            continue
        if kind == "xf":
            n = len(values)
            windings = tuple(node for j in range(n)
                             for node in measure_branch(device.nodes[2*j:2*j+2], f"{name}.w{j}", f"{index}/{j}"))
            graph.multiport("Transformer", windings, name=name, direction="right", params={
                "Windings": f"[{n-1} 1]", "n": "["+" ".join(map(_number, values))+"]",
                "Polarity": "+", "Lm": "inf", "im0": "0"})
            continue
        if kind == "l" and name.lower() in coupled:
            continue
        if kind == "a":
            if function_of(device) == "lsrc":
                p, n = device.nodes[:2]
                rout = params.get("rout", 0.)
                mid = f"@lsrc:{index}" if rout else n
                logic_parts.append((graph.branch("VoltageSource", p, mid, name=name), device))
                if rout:
                    graph.resistor(mid, n, rout, name + "_rout")
            elif function_of(device) in ("zoh", "dtf", "quant", "adc", "pid"):
                logic_parts.append((graph.branch("VoltageSource", device.nodes[2], "0", name=name), device))
            continue
        if len(device.nodes) < 2:
            raise UnsupportedModel(f"{name}: device kind {kind!r} ({device.form!r})")
        if name in loops["removed"]:
            if name in currents and name in loops["varying"]:
                # i = C(v) dV/dt with V = constant + sum coeff x V_s(t) (source_loops)
                rate = graph.weighted_sum([(graph.source_derivative(sources[s], steady), c)
                                           for s, c in loops["varying"][name].items()])
                if kind == "c":
                    graph.current_signals[name] = graph.gain(rate, values[0])
                else:
                    slope = graph.slope_signal(values, graph.voltage(*device.nodes[:2]), name + "_c")
                    product = graph.part("Product", direction="right",
                                         params={"IconShape": 2, "Inputs": "**", "DataType": 10})
                    graph.signals[slope].append((product, 2))
                    graph.signals[rate].append((product, 3))
                    graph.current_signals[name] = product, 1
            elif name in currents:
                graph.current_signals[name] = graph.constant(0.)
            continue
        offset = 0.
        if name in loops["moves"]:
            *nodes, offset = loops["moves"][name]
            p, n = measure_branch(tuple(nodes), name, index)
        else:
            p, n = measure_branch(device.nodes[:2], name, index)
        if name.lower() in replace_parts:
            ptype, pparams = replace_parts[name.lower()]
            graph.branch(ptype, p, n, name=name, params=pparams)
        elif kind == "r":
            if not math.isinf(values[0]):
                graph.resistor(p, n, values[0], name)
            else:
                graph.open_nodes.update((p, n))
        elif kind == "l":
            graph.branch("Inductor", p, n, name=name,
                         params={"L": _number(values[0]), "i_init": _number(params.get("ic", 0.))})
        elif kind == "c":
            graph.branch("Capacitor", p, n, name=name,
                         params={"C": _number(values[0]), "v_init": _number(params.get("ic", 0.) - offset)})
        elif kind == "cq":
            half = odd_curve(values) if not offset else None
            if offset:
                shifted = tuple(x for j in range(0, len(values), 2) for x in (values[j] - offset, values[j + 1]))
                graph.charge_branch(p, n, shifted, params.get("ic", 0.) - offset, name)
            elif half is not None:
                v, q = half
                graph.branch("SatCapacitor", p, n, name=name, params={
                    "V": "["+" ".join(map(_number, v))+"]", "Q": "["+" ".join(map(_number, q))+"]",
                    "v_init": _number(params.get("ic", 0.))})
            else:
                graph.charge_branch(p, n, values, params.get("ic", 0.), name)
        elif kind in ("v", "i"):
            quantity = "Voltage" if kind == "v" else "Current"
            if device.form == "dc":
                graph.branch("DC"+quantity+"Source", p, n, name=name,
                             params={kind.upper(): _number(values[0] if values else 0.)})
            elif device.form == "sin" and values[0] == 0 and all(v == 0 for v in values[3:5]):
                phase = math.radians(values[5]) if len(values) == 6 else 0.
                graph.branch("AC"+quantity+"Source", p, n, name=name,
                             params={kind.upper(): _number(values[1]), "w": _number(math.tau*values[2]),
                                     "phi": _number(phase)})
            else:
                part = graph.branch(quantity+"Source", p, n, name=name)
                graph.control(part, graph.source(device, steady))
        elif kind == "d" and "tau" in params:
            graph.charge_diode(p, n, params, name)
        elif kind == "d":
            ron, roff, vf = params["ron"], params["roff"], params["vf"]
            if math.isfinite(roff):
                if ron >= roff:
                    raise UnsupportedModel(f"{name}: diode slope ordering")
                graph.branch("Resistor", p, n, name=name+"_roff", params={"R": _number(roff)})
                ratio = 1.-ron/roff
                ron, vf = ron/ratio, vf/ratio
            graph.branch("Diode", p, n, name=name, params={"Ron": _number(ron), "Vf": _number(vf)})
        elif kind == "s" and device.form == "gate" and device.refs[0] in layer.writer:
            part = graph.switched_branch(p, n, params, 0, name)
            if part is not None:
                logic_parts.append((part, device))
        elif kind == "s" and device.form == "gate" and device.refs[0] in controlled_gates:
            part = graph.switched_branch(p, n, params, int(controlled_gates[device.refs[0]]), name)
            if part is not None:
                controlled_parts.append((part, device.refs[0]))
        elif kind == "s" and device.form == "gate" and device.refs[0] in (gate_signals or {}):
            edges, initial = gate_signals[device.refs[0]]
            part = graph.switched_branch(p, n, params, int(initial), name)
            if part is not None:
                graph.control(part, graph.edge_clock(edges, initial))
        elif kind == "s" and device.form == "gate":
            timing = gates.get(device.refs[0], 0)
            ron, roff = params["ron"], params["roff"]
            if isinstance(timing, int):
                resistance = ron if timing else roff
                if math.isfinite(resistance):
                    graph.resistor(p, n, resistance, name)
                else:
                    graph.open_nodes.update((p, n))
                continue
            part = graph.switched_branch(p, n, params, int(timing[0][0] == 0), name)
            if part is not None:
                graph.control(part, graph.clock(timing, deck.period))
        elif kind in ("s", "w"):
            part = graph.switched_branch(p, n, params, int(params.get("init", 0)), name)
            if part is not None:
                sensed.append((part, device))
        elif kind in ("e", "f", "g", "h"):
            part = graph.branch("VoltageSource" if kind in ("e", "h") else "CurrentSource", p, n, name=name)
            pending.append((part, device))
        else:
            raise UnsupportedModel(f"{name}: device kind {kind!r} ({device.form!r})")
    for source, terms in corrections.items():
        # the current the moved capacitors no longer draw through this source (source_loops)
        graph.current_signals[source] = graph.weighted_sum(
            [(graph.current_signals[source], 1.)] + [(graph.current_signals[cap], sign) for cap, sign in terms])
    for part, device in pending:
        if device.form == "linear":
            graph.control(part, graph.linear_signal(device, graph.current_signals.__getitem__))
            continue
        measured = (graph.voltage(*device.nodes[2:4]) if device.kind in ("e", "g")
                    else graph.current_signals[device.refs[0]])
        if device.form in ("laplace", "integ", "slew"):
            graph.control(part, graph.block_signal(device, measured, resets.get(device.name), layer))
        else:
            graph.control(part, graph.gain(measured, device.values[0]))
    if controlled_parts:
        signals = gate_control[1](graph)
        for part, gate in controlled_parts:
            graph.control(part, signals[gate])
    if layer:
        def gate_signal(bit):
            timing = gates.get(bit, 0)
            if bit not in gates:
                raise UnsupportedModel(f"bit {bit!r} is read by an A card but neither written by one nor a "
                                       "scheduled gate")
            return graph.constant(float(timing)) if isinstance(timing, int) else graph.clock(timing, deck.period)
        logic = plecs_discrete.Context(layer, graph, gate_signal, graph.current_signals.__getitem__)
        for part, device in logic_parts:
            if device.kind == "a" and function_of(device) == "lsrc":
                logic.lsrc(device, part)
            elif device.kind == "a":
                logic.card(device)
                logic.wiring.append((device.name, part, 3))
            else:
                logic.wiring.append((device.refs[0], part, 3))
        for bit, integ in graph.reset_ports:
            logic.wiring.append((bit, integ, 3))
        logic.wire()
    for part, device in sensed:
        measured = graph.voltage(*device.nodes[2:4]) if device.kind == "s" else graph.current_signals[device.refs[0]]
        graph.control(part, graph.relay(measured, dict(device.params), current=device.kind == "w"))
    for label, item in requested:
        source = (graph.voltage(*item[1:]) if item[0] == "v" else graph.charge_signals[item[1]] if item[0] == "q"
                  else graph.current_signals[item[1]])
        graph.output(source, label)
    return graph.emit(model_name, duration, settings), tuple(graph.outputs)
