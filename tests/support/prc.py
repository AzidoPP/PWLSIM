"""Closed form of the ideal parallel-resonant converter (series L, shunt C, load across C) with a current-sink output,
full-bridge drive +/- Vg and a full-bridge rectifier (Erickson, Fundamentals of Power Electronics, eqs. 22.103-22.107,
state-plane analysis).  Normalisation: R0 = sqrt(L / C), w0 = 1 / sqrt(L C), F = fs / f0, gamma = w0 Ts / 2 = pi / F,
M = V / Vg, J = I R0 / Vg."""
import numpy as np
from scipy.optimize import fsolve

PI = np.pi


def j_critical(gam):
    """the CCM / DCM boundary current J(gamma)"""
    return -0.5 * np.sin(gam) + np.sqrt(np.sin(gam / 2)**2 + 0.25 * np.sin(gam)**2)


def ccm_ratio(J, gam):
    """conversion ratio M in continuous conduction (eqs. 22.103-22.104); nan outside its range"""
    c = np.cos(gam / 2)
    s = np.sin(gam / 2)
    arg = c + J * s
    if arg > 1 or arg < -1:
        return np.nan
    if abs(gam - PI) < 1e-12:
        return np.nan
    phi = -np.arccos(arg) if gam < PI else np.arccos(arg)
    return (2 / gam) * (phi - np.sin(phi) / c)


def dcm_solve(J, gam, guess=None):
    """discontinuous conduction (all output diodes conducting, v_C clamped at 0); unknowns alpha (arc after
    switching) and beta (arc before switching):  cos(a + b) - 2 cos a = -1,  -sin(a + b) + 2 sin a + (gam - b - a) = 2 J;
    M = (2 / gam)(J + beta) - 1.  Returns (M, alpha, beta, clamp length)"""
    def eqs(v):
        a, b = v
        return [np.cos(a + b) - 2 * np.cos(a) + 1,
                -np.sin(a + b) + 2 * np.sin(a) + (gam - b - a) - 2 * J]
    tries = []
    if guess is not None:
        tries.append(guess)
    for a0 in np.linspace(0.05, 3.0, 10):
        for b0 in np.linspace(0.02, gam - 0.02, 10):
            tries.append((a0, b0))
    for g in tries:
        sol, info, ier, msg = fsolve(eqs, g, full_output=True, xtol=1e-14)
        a, b = sol
        if ier != 1 or np.max(np.abs(eqs(sol))) > 1e-10:
            continue
        clamp = gam - a - b
        if a > 0 and b > 0 and clamp >= -1e-12:
            M = (2 / gam) * (J + b) - 1
            if M >= -1e-12:
                return M, a, b, clamp
    return (np.nan, np.nan, np.nan, np.nan)


def conversion_ratio(J, gam, guess=None):
    """(M, 'CCM' | 'DCM') of the ideal converter with current-sink load"""
    if J <= j_critical(gam) and abs(gam - PI) > 1e-12:
        M = ccm_ratio(J, gam)
        if np.isfinite(M):
            return M, 'CCM'
    r = dcm_solve(J, gam, guess)
    return r[0], 'DCM'
