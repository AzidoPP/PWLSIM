"""Conservative MOS terminal charge laws on drain/source and gate/source coordinates."""

from dataclasses import dataclass
import math

import numpy as np

from .assembly import element_batch
from .charge import ChargeCurve
from .fitting import fit_cv
from .interpolation import capacitance_samples


def align_terminal_cv(coss, crss, ciss, *, c_zero=(None, None, None)):
    """Align three separately digitized (voltage, capacitance) traces in V and F.

    Interpolate each measured C linearly in physical voltage. Return the exact
    union of their knots on the common range from zero to the smallest final bias.
    Supply a zero-bias capacitance for each trace that starts above zero.
    """
    zero = tuple(c_zero)
    if len(zero) != 3:
        raise ValueError("c_zero requires Coss, Crss and Ciss entries in that order")
    data = [capacitance_samples(*trace, c0) for trace, c0 in zip((coss, crss, ciss), zero)]
    maximum = min(v[-1] for v, _ in data)
    grid = np.unique(np.concatenate([v[v <= maximum] for v, _ in data]))
    return (grid, *(np.interp(grid, v, c) for v, c in data))


def _terminal_data(vds, coss, crss, ciss):
    v, co, cr, ci = (np.asarray(a, dtype=float) for a in (vds, coss, crss, ciss))
    if v.ndim != 1 or len(v) < 2 or any(a.shape != v.shape for a in (co, cr, ci)):
        raise ValueError("terminal capacitances must share a one-dimensional voltage grid")
    if not all(np.all(np.isfinite(a)) for a in (v, co, cr, ci)) or np.any(co <= cr) or np.any(ci <= cr):
        raise ValueError("finite Coss and Ciss must both exceed Crss on the measured grid")
    return v, co, cr, ci


def _matrix(dd, dg, gg):
    dd, dg, gg = np.broadcast_arrays(dd, dg, gg)
    result = np.empty(dd.shape+(2,2))
    result[...,0,0] = dd
    result[...,0,1] = result[...,1,0] = dg
    result[...,1,1] = gg
    return result


@dataclass(frozen=True)
class MosfetCaps:
    """Independent two-terminal charge laws on Vds, Vdg and Vgs respectively."""

    ds: ChargeCurve
    gd: ChargeCurve
    gs: ChargeCurve

    def __post_init__(self):
        if not all(isinstance(c, ChargeCurve) for c in (self.ds, self.gd, self.gs)):
            raise TypeError("ds, gd and gs must be ChargeCurve objects")

    def output_curve(self):
        """Output charge for a gate shorted to the intrinsic source."""
        v = np.union1d(self.ds.voltage, self.gd.voltage)
        return ChargeCurve(v, self.ds.q(v) + self.gd.q(v))

    @classmethod
    def from_terminal_cv(cls, vds, coss, crss, ciss, segments, *, gate_bias_vds):
        """Extract Cds=Coss-Crss and Cgd=Crss at Vgs=0. Freeze Cgs=Ciss-Crss at
        the specified drain bias (V). A measured Qgs(Vgs) can be supplied to the constructor.
        """
        v, co, cr, ci = _terminal_data(vds, coss, crss, ciss)
        if not v[0] <= gate_bias_vds <= v[-1]:
            raise ValueError("gate bias point must lie on the drain sweep")
        return cls(fit_cv(v, co-cr, segments), fit_cv(v, cr, segments),
                   ChargeCurve.linear(np.interp(gate_bias_vds, v, ci-cr)))

    def charges(self, vds, vgs):
        """Drain, gate and source charge in C; terminal currents enter the device."""
        qgd = self.gd.q(np.asarray(vds)-vgs)
        qd, qg = self.ds.q(vds)+qgd, self.gs.q(vgs)-qgd
        return qd, qg, -qd-qg

    def energy(self, vds, vgs):
        return self.ds.energy(vds)+self.gd.energy(np.asarray(vds)-vgs)+self.gs.energy(vgs)

    def capacitance_matrix(self, vds, vgs):
        """∂(Qd,Qg)/∂(Vds,Vgs) in F, with the source as common reference."""
        m = self.gd.incremental(np.asarray(vds)-vgs)
        return _matrix(self.ds.incremental(vds)+m, -m, self.gs.incremental(vgs)+m)

    def biases(self, name, vds, vgs=None):
        """AC bias mapping. Omit vgs for a source-tied level-2 gate."""
        if vgs is None:
            return self.output_curve().bias(name+".oss", vds)
        ports = ((".ds", self.ds, vds), (".gd", self.gd, vds-vgs), (".gs", self.gs, vgs))
        return {name+n: v for n, cap, v in ports if cap.constant_capacitance is None}

    def add_to(self, circuit, name, drain, gate, source, vds, vgs):
        """Stamp the three-terminal network and return an expression for Vgs."""
        with element_batch(circuit) as batch:
            self.ds.add_to(batch, name+".ds", drain, source, v0=vds)
            self.gd.add_to(batch, name+".gd", drain, gate, v0=vds-vgs)
            self.gs.add_to(batch, name+".gs", gate, source, v0=vgs)
        return name+".gs.v"


@dataclass(frozen=True)
class TerminalChargeSurface:
    """Passive extension of all three drain-bias C traces measured at Vgs=0.

    Two identical capacitors sense Vds±ratio*Vgs through a signed ideal XF. At
    Vgs=0 their cross terms cancel and their gate contributions add. The ratio
    specifies an off-axis continuation that a single drain sweep cannot identify.
    """

    ds: ChargeCurve
    gd: ChargeCurve
    pair: ChargeCurve
    ratio: float

    def __post_init__(self):
        if not all(isinstance(c, ChargeCurve) for c in (self.ds, self.gd, self.pair)):
            raise TypeError("surface branches must be ChargeCurve objects")
        if not math.isfinite(self.ratio) or self.ratio <= 0:
            raise ValueError("surface ratio must be finite and positive")

    @classmethod
    def from_terminal_cv(cls, vds, coss, crss, ciss, segments, *, ratio=None):
        """Use Cpair=(Ciss-Crss)/(2k²), Cgd=Crss, Cds=Coss-Crss-2Cpair.

        Default k²=2 max[(Ciss-Crss)/(Coss-Crss)] leaves at least half the measured
        drain-only capacitance in the direct branch. All constituent slopes are positive.
        """
        v, co, cr, ci = _terminal_data(vds, coss, crss, ciss)
        if ratio is None:
            ratio = math.sqrt(2*np.max((ci-cr)/(co-cr)))
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("surface ratio must be finite and positive")
        cp = ((ci-cr)/ratio)/(2*ratio)
        direct = co-cr-2*cp
        if np.any(direct <= 0):
            raise ValueError("increase ratio to give positive direct drain capacitance")
        return cls(fit_cv(v, direct, segments), fit_cv(v, cr, segments), fit_cv(v, cp, segments), ratio)

    def output_curve(self):
        v = np.unique(np.r_[self.ds.voltage, self.gd.voltage, self.pair.voltage])
        return ChargeCurve(v, self.ds.q(v)+self.gd.q(v)+2*self.pair.q(v))

    def charges(self, vds, vgs):
        """Terminal charges from power-preserving reflection of each branch's charge."""
        d, g, k = np.asarray(vds), np.asarray(vgs), self.ratio
        qgd = self.gd.q(d-g)
        a, b = self.pair.q(d+k*g), self.pair.q(d-k*g)
        qd = self.ds.q(d)+qgd+a+b
        qg = -qgd+k*(a-b)
        return qd, qg, -qd-qg

    def energy(self, vds, vgs):
        d, g, k = np.asarray(vds), np.asarray(vgs), self.ratio
        return self.ds.energy(d)+self.gd.energy(d-g)+self.pair.energy(d+k*g)+self.pair.energy(d-k*g)

    def capacitance_matrix(self, vds, vgs):
        """Reciprocal incremental two-port in F; each positive branch adds c*a*aᵀ."""
        d, g, k = np.asarray(vds), np.asarray(vgs), self.ratio
        m = self.gd.incremental(d-g)
        plus, minus = self.pair.incremental(d+k*g), self.pair.incremental(d-k*g)
        both = plus+minus
        return _matrix(self.ds.incremental(d)+m+both, -m+k*(plus-minus), m+k*k*both)

    def biases(self, name, vds, vgs=None):
        if vgs is None:
            return self.output_curve().bias(name+".oss", vds)
        ports = ((".ds", self.ds, vds), (".gd", self.gd, vds-vgs),
                 (".plus", self.pair, vds+self.ratio*vgs), (".minus", self.pair, vds-self.ratio*vgs))
        return {name+n: v for n, cap, v in ports if cap.constant_capacitance is None}

    def add_to(self, circuit, name, drain, gate, source, vds, vgs):
        p, m = name+".gate_plus", name+".gate_minus"
        with element_batch(circuit) as batch:
            batch.XF(name+".ratio", [(gate, source, 1.), (p, source, -self.ratio), (m, source, self.ratio)])
            self.ds.add_to(batch, name+".ds", drain, source, v0=vds)
            self.gd.add_to(batch, name+".gd", drain, gate, v0=vds-vgs)
            self.pair.add_to(batch, name+".plus", drain, p, v0=vds+self.ratio*vgs)
            self.pair.add_to(batch, name+".minus", drain, m, v0=vds-self.ratio*vgs)
        return name+".ratio.w0.v"
