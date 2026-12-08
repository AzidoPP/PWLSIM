"""A user's own two-winding transformer model, kept OUTSIDE the engine: geometry and material parameters ->
a reluctance network (core path with an air gap, leakage path of the winding window) -> the inductance matrix of two
coupled inductors, the winding resistances and the capacitances of the windings -> circuit elements of a
pwlsim.Circuit; after the solve, the losses from the solved waveforms (copper with a frequency-dependent resistance
factor per harmonic, core by the improved generalised Steinmetz equation (iGSE) on the core flux density).

The engine knows nothing about this module: it receives resistors, coupled inductors (L + K) and capacitors.
Numbers are generic (an ungapped-ferrite-sized core with a 0.2 mm gap, 10 : 100 turns)."""
from dataclasses import dataclass
import math

import numpy as np

MU0 = 4e-7 * math.pi
EPS0 = 8.8541878128e-12
RHO_CU = 1.72e-8                # ohm m at 20 C


@dataclass(frozen=True)
class Design:
    N_p: int = 10                   # primary turns
    N_s: int = 100                  # secondary turns
    A_e: float = 1.5e-4             # core cross section, m^2
    l_e: float = 0.10               # magnetic path length, m
    mu_r: float = 2000.0            # relative permeability of the core material
    gap: float = 0.2e-3             # total air gap, m
    h_w: float = 20e-3              # winding window height (winding width), m
    mlt: float = 60e-3              # mean length of a turn, m
    d_ps: float = 0.5e-3            # insulation distance primary - secondary, m
    b_p: float = 1.0e-3             # radial build of the primary, m
    b_s: float = 2.0e-3             # radial build of the secondary, m
    eps_r: float = 3.0              # relative permittivity of the insulation
    C_s_self: float = 20e-12        # lumped self capacitance of the secondary, F
    wire_p: float = 0.5e-3          # conductor diameter, m (primary: one layer, 4 wires in parallel)
    strands_p: int = 4
    layers_p: int = 1
    wire_s: float = 0.2e-3          # secondary: 4 layers of one wire
    strands_s: int = 1
    layers_s: int = 4
    steinmetz: tuple = (2.0, 1.4, 2.6)   # k, alpha, beta: P_v = k f^alpha B^beta (W/m^3, f in Hz, B in T)


class Transformer:
    """Equivalent circuit of a Design.  inductance_matrix() / R_dc() / capacitances() are the model; add_to() puts it
    into a circuit; copper_loss() / core_loss() evaluate a solved Result."""

    def __init__(self, design=Design()):
        self.d = design

    # ---- reluctance network -> inductances
    def core_reluctance(self):
        d = self.d
        return d.l_e / (MU0 * d.mu_r * d.A_e) + d.gap / (MU0 * d.A_e)

    def leakage_permeance(self):
        """window leakage of two concentric windings: mu0 MLT (d_ps + (b_p + b_s) / 3) / h_w (per turn^2)"""
        d = self.d
        return MU0 * d.mlt * (d.d_ps + (d.b_p + d.b_s) / 3.0) / d.h_w

    def inductance_matrix(self):
        """[[L_p, M], [M, L_s]]: the core flux links both windings, the leakage permeance is split equally"""
        d = self.d
        pc, pl = 1.0 / self.core_reluctance(), self.leakage_permeance()
        return np.array([[d.N_p**2 * (pc + pl / 2), d.N_p * d.N_s * pc],
                         [d.N_p * d.N_s * pc, d.N_s**2 * (pc + pl / 2)]])

    # ---- windings
    def R_dc(self, winding):
        d = self.d
        n, wire, strands = (d.N_p, d.wire_p, d.strands_p) if winding == "p" else (d.N_s, d.wire_s, d.strands_s)
        return RHO_CU * n * d.mlt / (strands * math.pi * wire**2 / 4)

    def F_r(self, winding, f):
        """AC resistance factor of a layered winding (Dowell; round wire as the square conductor of equal area,
        xi = sqrt(pi) / 2 d / delta):  xi [(sinh 2xi + sin 2xi) / (cosh 2xi - cos 2xi)
        + 2 (m^2 - 1) / 3 (sinh xi - sin xi) / (cosh xi + cos xi)]"""
        d = self.d
        wire, m = (d.wire_p, d.layers_p) if winding == "p" else (d.wire_s, d.layers_s)
        if f <= 0:
            return 1.0
        xi = math.sqrt(math.pi) / 2 * wire / math.sqrt(RHO_CU / (math.pi * f * MU0))
        skin = (math.sinh(2 * xi) + math.sin(2 * xi)) / (math.cosh(2 * xi) - math.cos(2 * xi))
        proximity = (math.sinh(xi) - math.sin(xi)) / (math.cosh(xi) + math.cos(xi))
        return xi * (skin + 2 * (m**2 - 1) / 3 * proximity)

    def capacitances(self):
        """C_ps between the windings (plate capacitor over the window), C_s across the secondary"""
        d = self.d
        return EPS0 * d.eps_r * d.mlt * d.h_w / d.d_ps, d.C_s_self

    # ---- circuit
    def add_to(self, ckt, prefix, p1, p2, s1, s2):
        """primary between p1 (dot) and p2, secondary between s1 (dot) and s2.  Returns the element names."""
        x = prefix
        L = self.inductance_matrix()
        C_ps, C_s = self.capacitances()
        ckt.R(x + "_Rp", p1, x + "_p", self.R_dc("p"))
        ckt.L(x + "_Lp", x + "_p", p2, L[0, 0])
        ckt.R(x + "_Rs", s1, x + "_s", self.R_dc("s"))
        ckt.L(x + "_Ls", x + "_s", s2, L[1, 1])
        ckt.K(x + "_K", [x + "_Lp", x + "_Ls"], L)
        ckt.C(x + "_Cps1", p1, s1, C_ps / 2)
        ckt.C(x + "_Cps2", p2, s2, C_ps / 2)
        ckt.C(x + "_Cs", s1, s2, C_s)
        self.names = dict(Rp=x + "_Rp", Rs=x + "_Rs", Lp=x + "_Lp", Ls=x + "_Ls")
        return self.names

    # ---- losses from a solved Result
    def copper_loss(self, res, f, nmax=40, ac=True):
        """sum over the windings and harmonics of R_dc F_r(k f) I_k^2 (I_k: rms of harmonic k, k = 0 the mean);
        ac=False: R_dc I_rms^2"""
        total = 0.0
        for w, name in (("p", self.names["Rp"]), ("s", self.names["Rs"])):
            if not ac:
                total += self.R_dc(w) * res.rms(name + ".i")**2
                continue
            harmonics = res.harmonic_rms(name + ".i", nmax)
            total += sum(self.R_dc(w) * self.F_r(w, k * f) * harmonics[k]**2 for k in range(nmax + 1))
        return total

    def flux_density(self, res):
        """core flux density B(t) = (N_p i_p + N_s i_s) / (R_core A_e) at the sample times of the Result"""
        d = self.d
        t, ip = res.wave(self.names["Lp"] + ".i")
        _, is_ = res.wave(self.names["Ls"] + ".i")
        return t, (d.N_p * ip + d.N_s * is_) / (self.core_reluctance() * d.A_e)

    def core_loss(self, res, period):
        """iGSE: P_v = k_i dB^(beta - alpha) (1 / T) int |dB/dt|^alpha dt (one loop per period), times A_e l_e"""
        k, alpha, beta = self.d.steinmetz
        theta = np.linspace(0.0, 2 * np.pi, 20001)
        integral = np.trapz(np.abs(np.cos(theta))**alpha, theta)
        ki = k / ((2 * np.pi)**(alpha - 1) * integral * 2**(beta - alpha))
        t, b = self.flux_density(res)
        dt = np.diff(t)
        keep = dt > 0
        rate = np.abs(np.diff(b)[keep] / dt[keep])
        swing = float(b.max() - b.min())
        density = ki * swing**(beta - alpha) * float(np.sum(rate**alpha * dt[keep])) / period
        return density * self.d.A_e * self.d.l_e, swing
