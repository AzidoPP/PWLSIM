"""A full-bridge converter with the user's transformer (transformer.py) and a diode bridge: steady state, then the
transformer losses evaluated by the user's model from the solved waveforms.

Checks: the engine's energy balance; the copper loss at DC resistance from the model (R I_rms^2 of the two winding
resistors) equals the engine's own dissipation in them; the solved core flux swing against the volt-seconds of the
primary (V_in T / 2 / (N_p A_e)); the AC copper loss is not below the DC one; the iGSE core loss of a sinusoidal
flux equals the Steinmetz equation.

usage: python -B run.py   (from any folder; the model is imported from this folder)"""
import math

import numpy as np
import pwlsim as P

from transformer import Design, Transformer

F, VIN = 100e3, 24.0
T = 1.0 / F


def converter(xf):
    c = P.Circuit("full bridge with a user transformer")
    c.V("Vin", "bus", "0", VIN)
    for name, a, b, gate in (("Q1", "bus", "a", "g1"), ("Q2", "a", "0", "g2"),
                             ("Q3", "bus", "b", "g3"), ("Q4", "b", "0", "g4")):
        c.SW(name, a, b, 0.02, 1e9, gate=gate)
    xf.add_to(c, "X", "a", "b", "s1", "s2")
    for name, a, k in (("D1", "s1", "out"), ("D2", "s2", "out"), ("D3", "ret", "s1"), ("D4", "ret", "s2")):
        c.D(name, a, k, 0.7, 0.05, 1e9)
    c.C("Cout", "out", "ret", 10e-6)
    c.R("Rload", "out", "ret", 500.0)
    c.R("Rbleed", "ret", "0", 1e6)          # DC reference of the isolated secondary
    return c


def main():
    xf = Transformer(Design())
    sim = P.Simulator(converter(xf), T, P.fullbridge(T), precision='required')
    res = sim.steady_state()
    vout = res.avg("Cout.v")
    balance = res.balance()
    assert balance["rel"] < 1e-9, balance

    p_dc_model = xf.copper_loss(res, F, ac=False)
    p_dc_engine = res.power("X_Rp") + res.power("X_Rs")
    assert abs(p_dc_model - p_dc_engine) <= 1e-9 * p_dc_engine, (p_dc_model, p_dc_engine)
    p_cu = xf.copper_loss(res, F, nmax=40)
    assert p_cu >= p_dc_model, (p_cu, p_dc_model)

    p_core, swing = xf.core_loss(res, T)
    volt_seconds = VIN * T / 2 / (xf.d.N_p * xf.d.A_e)
    assert abs(swing - volt_seconds) < 0.05 * volt_seconds, (swing, volt_seconds)

    # the iGSE of a sine is the Steinmetz equation (k_i is defined that way): a check of the loss routine itself
    k, alpha, beta = xf.d.steinmetz
    t = np.linspace(0.0, T, 4001)
    sine = type("Sine", (), {})()
    sine.wave = lambda name: (t, (0.05 * np.sin(2 * np.pi * F * t) if name.endswith("Lp.i") else 0 * t)
                              * xf.core_reluctance() * xf.d.A_e / xf.d.N_p)
    p_sine, _ = xf.core_loss(sine, T)
    p_steinmetz = k * F**alpha * 0.05**beta * xf.d.A_e * xf.d.l_e
    assert abs(p_sine - p_steinmetz) < 1e-3 * p_steinmetz, (p_sine, p_steinmetz)

    L = xf.inductance_matrix()
    print("PASS user transformer: L_p %.2f uH, L_s %.1f uH, k %.4f, C_ps %.1f pF; output %.2f V, energy balance %.1e"
          % (L[0, 0] * 1e6, L[1, 1] * 1e6, L[0, 1] / math.sqrt(L[0, 0] * L[1, 1]), xf.capacitances()[0] * 1e12,
             vout, balance["rel"]))
    print("PASS losses from the solved waveforms: copper %.3f W (DC part %.3f W = the engine's resistor dissipation), "
          "core %.3f W at a flux swing of %.4f T (volt-seconds %.4f T)" % (p_cu, p_dc_model, p_core, swing, volt_seconds))
    return dict(vout=vout, copper=p_cu, core=p_core)


if __name__ == "__main__":
    main()
