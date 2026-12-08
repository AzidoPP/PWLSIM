"""Translate unit-checked device-class records into public macro arguments."""

import math

from .diodes import DiodeLaw, ForwardRecovery
from .esr import fit_esr
from .fitting import fit_cv
from .hysteresis import fit_major_loop
from .magnetics import fit_bh
from .mosfet import Channel, MillerGate
from .passives import ceramic_curve
from .recovery import fit_recovery
from .terminal_charge import MosfetCaps, TerminalChargeSurface, align_terminal_cv


def _kind(p, kind):
    if p.device_class != kind:
        raise ValueError(f"expected {kind} parameter set, received {p.device_class}")


def mosfet_parameters(p, *, level, segments):
    """Return kwargs for add_mosfet. The caller supplies electrical pins and logic names."""
    _kind(p, "nmos")
    if level not in (0, 1, 2, 3):
        raise ValueError("MOSFET level must be 0, 1, 2 or 3")
    args = {"level": level}
    if level == 0:
        return args
    args["channel"] = Channel(p.value("ron", "ohm"), p.value("roff", "ohm") if "roff" in p.fields else math.inf)
    if "body_vf" in p.fields or "body_ron" in p.fields:
        args["body"] = DiodeLaw(p.value("body_vf", "V"), p.value("body_ron", "ohm"),
                                tau=p.value("body_tau", "s") if "body_tau" in p.fields else None)
    if level >= 2:
        kinds = ("coss", "crss", "ciss")
        traces = [(p.value("vds_"+k if "vds_"+k in p.fields else "vds", "V"), p.value(k, "F")) for k in kinds]
        zero = [p.value(k+"_zero", "F") if k+"_zero" in p.fields else None for k in kinds]
        data = (*align_terminal_cv(*traces, c_zero=zero), segments)
        if "gate_bias_vds" in p.fields:
            if "surface_ratio" in p.fields:
                raise ValueError("choose a Cgs drain-bias slice or the terminal-surface ratio")
            args["caps"] = MosfetCaps.from_terminal_cv(*data, gate_bias_vds=p.value("gate_bias_vds", "V"))
        else:
            ratio = p.value("surface_ratio", "1") if "surface_ratio" in p.fields else None
            args["caps"] = TerminalChargeSurface.from_terminal_cv(*data, ratio=ratio)
    if level == 3:
        args["driver"] = MillerGate(p.value("rg", "ohm"), p.value("threshold", "V"), p.value("plateau", "V"),
                                   p.value("band", "V"), p.value("weak_resistance", "ohm"))
        if "source_inductance" in p.fields:
            args["source_inductance"] = p.value("source_inductance", "H")
    return args


def rectifier_parameters(p, *, segments):
    """Return kwargs for add_diode. Recovery observations refer to a single ramp and dwell."""
    _kind(p, "rectifier")
    observed = {k: p.value(k, unit) for k, unit in (("trr", "s"), ("qrr", "C"), ("irrm", "A")) if k in p.fields}
    tau = None
    if observed:
        dwell = p.value("forward_dwell", "s") if "forward_dwell" in p.fields else None
        tau = fit_recovery(p.value("forward_current", "A"), p.value("di_dt", "A/s"), forward_dwell=dwell, **observed).tau
    elif "tau" in p.fields:
        tau = p.value("tau", "s")
    off = p.value("roff", "ohm") if "roff" in p.fields else math.inf
    fr_keys = ("fr_current", "fr_excess_v", "fr_time", "fr_fraction")
    forward = None
    if any(k in p.fields for k in fr_keys):
        forward = ForwardRecovery.from_step(*(p.value(k, u) for k, u in zip(fr_keys, ("A","V","s","1"))))
    args = {"law": DiodeLaw(p.value("vf", "V"), p.value("ron", "ohm"), off, tau, forward)}
    if "cj" in p.fields:
        args["junction"] = fit_cv(p.value("reverse_voltage", "V"), p.value("cj", "F"), segments)
    return args


def magnetic_curve(p, *, segments=None):
    """Convert a magnetic material and core-geometry record to a winding law."""
    _kind(p, "magnetic")
    return fit_bh(p.value("h", "A/m"), p.value("b", "T"), turns=p.value("turns", "1"),
                  area=p.value("area", "m2"), length=p.value("length", "m"),
                  gap=p.value("gap", "m"), segments=segments)


def magnetic_loop(p, *, segments=None):
    """Fit measured ascending and descending H(B) branches from a magnetic record."""
    _kind(p, "magnetic")
    return fit_major_loop(p.value("loop_b","T"), p.value("loop_h_up","A/m"), p.value("loop_h_down","A/m"),
                          turns=p.value("turns","1"), area=p.value("area","m2"), length=p.value("length","m"),
                          gap=p.value("gap","m"), segments=segments)


def capacitor_parameters(p, *, segments):
    """Return kwargs for add_capacitor using an even ceramic charge law and an ESR fit."""
    _kind(p, "ceramic")
    cap = ceramic_curve(p.value("voltage", "V"), p.value("capacitance", "F"), segments)
    esr = fit_esr(p.value("frequency", "Hz"), p.value("esr", "ohm"),
                  rc_hz=p.value("rc_hz", "Hz") if "rc_hz" in p.fields else (),
                  rl_hz=p.value("rl_hz", "Hz") if "rl_hz" in p.fields else ())
    return {"capacitance": cap, "esr": esr.ladder, "esl": p.value("esl", "H")}
