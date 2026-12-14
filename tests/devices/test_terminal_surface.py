"""Independent terminal admittance, charge and closed-cycle work checks."""

from tests.support.numeric import finite_max
from .checks import error, run
import numpy as np
import pwlsim as P
from pwlx.devices import Channel, MosfetCaps, TerminalChargeSurface, add_mosfet, align_terminal_cv
from .test_mosfet import miller_cycle, slew_durations


def measurements():
    v = np.array([0., 2., 7., 19., 42.])
    co = np.array([3.70, 3.15, 1.92, 1.27, .95])*1e-9
    cr = np.array([.62, .40, .22, .14, .07])*1e-9
    ci = np.array([4.85, 4.10, 3.25, 2.65, 2.4])*1e-9
    return v, co, cr, ci


def test_three_capacitance_traces():
    """Both AC drive columns give jw*[[Coss,-Crss],[-Crss,Ciss]] at Vgs=0.
    All measured knots are retained, so each interval has its mean measured slopes.
    """
    v, co, cr, ci = measurements()
    cs = TerminalChargeSurface.from_terminal_cv(v, co, cr, ci, len(v)-1)
    c = P.Circuit()
    c.V("drain", "d", 0, 0)
    c.V("gate", "g", 0, 0)
    add_mosfet(c, "Q", "d", 0, level=2, gate="logic", gate_pin="g", caps=cs, channel=Channel(.1))
    f = np.array([63e3, 3e6])
    jw = 2j*np.pi*f
    worst = 0.
    for j, bias_v in enumerate((v[1:]+v[:-1])/2):
        bias = cs.biases("Q", bias_v, 0.)
        for src, expected in (("drain", (co, -cr)), ("gate", (-cr, ci))):
            r = P.ac_analysis(c, f, {src: 1}, bias=bias)
            for output, reference in zip(("drain", "gate"), expected):
                worst = finite_max(worst, error(-r.i(output)/jw, np.mean(reference[j:j+2])))
    return worst, 1e-12


def test_independent_digitization_axes():
    """Integrate each original C trace on the 0–48 V intersection. Shared
    union knots preserve all physical-voltage trapezoids and the input-bias slice.
    """
    curves = (([.5, 3., 15., 64.], [4., 3., 1.8, .9]),
              ([0., 2., 12., 48.], [.8, .5, .25, .1]),
              ([1., 8., 32., 55.], [5., 4.2, 3.6, 3.4]))
    raw = [(np.array(v), np.array(c)*1e-9) for v,c in curves]
    grid, co, cr, ci = align_terminal_cv(*raw, c_zero=(4.5e-9,None,5.2e-9))
    assert grid[-1] == 48. and np.array_equal(grid, [0,.5,1,2,3,8,12,15,32,48])
    a = MosfetCaps.from_terminal_cv(grid,co,cr,ci,4, gate_bias_vds=18.)
    surface = TerminalChargeSurface.from_terminal_cv(grid,co,cr,ci,4)
    original_v = np.r_[0., raw[0][0]]
    original_c = np.r_[4.5e-9,raw[0][1]]
    cuts = np.r_[original_v[original_v < 48.],48.]
    qo = np.trapz(np.interp(cuts, original_v, original_c), cuts)
    qr = np.trapz(raw[1][1], raw[1][0])
    cgs = np.interp(18.,raw[2][0],raw[2][1])-np.interp(18.,raw[1][0],raw[1][1])
    return finite_max(error(a.output_curve().q(48.), qo), error(surface.output_curve().q(48.), qo),
               error(a.gd.q(48.), qr), error(a.gs.incremental(3.), cgs)), 1e-12


def test_terminal_charge_cycle():
    """A rectangle in terminal-charge space starts at a nonzero electrical bias.
    Injected currents fix ΔQd and ΔQg independently. For this conservative passive
    multiport, source work = Δstored energy along each side and zero over the cycle.
    """
    cs = TerminalChargeSurface.from_terminal_cv(*measurements(), 4)
    d0, g0, dt = 9., 1.2, 50e-9
    c = P.Circuit()
    c.I("id", 0, "d", 0.)
    c.I("ig", 0, "g", 0.)
    add_mosfet(c, "Q", "d", 0, level=2, gate="logic", gate_pin="g", caps=cs,
               channel=Channel(.1), vds0=d0, vgs0=g0)
    sim = P.Simulator(c, dt, {"logic": 0}, steps=64, tol_event=1e-21)
    initial = np.array(cs.charges(d0, g0)[:2])
    injected = np.zeros(2)
    previous = None
    work, abs_work, worst = 0., 0., 0.
    for j, (di, gi) in enumerate(((.48, 0), (0, .26), (-.48, 0), (0, -.26))):
        c.set("id", di)
        c.set("ig", gi)
        r = sim.transient((j+1)*dt, t0=j*dt, x0=previous)
        assert not r.info["start_jumps"]
        previous = r.x1
        injected += dt*np.array([di, gi])
        d, g = r.value("v(d)", "end"), r.value("v(g)", "end")
        qd, qg, qs = cs.charges(d, g)
        external = -r.energy("id")-r.energy("ig")
        work += external
        abs_work += abs(external)
        worst = finite_max(worst, error([qd, qg], initial+injected, 25e-9), abs(qd+qg+qs)/25e-9,
                    error(cs.energy(d, g), r.stored_energy()),
                    error(external, r.stored_energy()-r.stored_energy(which="start"), 1e-6))
    return finite_max(worst, abs(work)/abs_work, error([d, g], [d0, g0])), 1e-9


def test_off_axis_reciprocity():
    """Independent AC columns and small voltage displacements test dQ/dV off
    the calibration line. Stored energy obeys grad(W)=Vᵀ C with V=(Vds,Vgs).
    At an exact knee a symmetric finite step in j adds h*(Cjj+−Cjj−)/4
    to that mean derivative. The two half-step charge increments give this term.
    """
    source = measurements()
    models = (MosfetCaps.from_terminal_cv(*source,4,gate_bias_vds=7.),
              TerminalChargeSurface.from_terminal_cv(*source,4))
    worst = 0.
    for cs in models:
        c = P.Circuit()
        c.V("d","d",0,0)
        c.V("g","g",0,0)
        add_mosfet(c,"Q","d",0,level=2, gate="clock",gate_pin="g",channel=Channel(.1),caps=cs)
        vd, vg = np.meshgrid([1.3,4.5,11.2,22.1,36.4],[-.7,1.1,3.3,6.4])
        matrices = cs.capacitance_matrix(vd,vg)
        assert np.all(np.linalg.eigvalsh(matrices) > 0)
        for (d,g), cm in zip(zip(vd.flat,vg.flat), matrices.reshape(-1,2,2)):
            idx = np.array([d,g])
            scale = np.max(abs(cm))
            h = 1e-4
            for j, pin in enumerate(("d","g")):
                ac = P.ac_analysis(c, 1e5, {pin:1.}, bias=cs.biases("Q", d, g))
                actual = -np.array([ac.i("d")[0],ac.i("g")[0]])/(2j*np.pi*1e5)
                da = np.eye(2)[j]*h
                plus, minus = idx+da, idx-da
                qp, qm = np.array(cs.charges(*plus)[:2]), np.array(cs.charges(*minus)[:2])
                dq = (qp-qm)/(2*h)
                correction = (qp[j]+qm[j]-2*cs.charges(d,g)[j])/4
                de = (cs.energy(*plus)-cs.energy(*minus))/(2*h)-correction
                worst = finite_max(worst, error(actual,cm[:,j],scale), error(dq, cm[:,j],scale),
                            error(de, np.dot(idx,cm[:,j]), scale*finite_max(abs(d),abs(g))))
    return worst, 1e-9


def test_nonlinear_miller_charge():
    """The 90–10% drain transition needs ΔQg at the plateau, including all
    cross-capacitances. For a finite band, Qg increases monotonically with Vgs
    at fixed Vds. Evaluating opposite endpoints bounds both edge charges.
    Divide by the smallest/largest gate current to bound measured time.
    """
    cs = TerminalChargeSurface.from_terminal_cv(*measurements(), 4)
    band, plateau, rg = .2, 4., 20.
    r = miller_cycle(band=band, capacitances=cs)
    def gate_q(d, g):
        return cs.charges(d, g)[1]
    a, b = 32.4, 3.6
    central = gate_q(b, plateau)-gate_q(a, plateau)
    low = gate_q(b, plateau-band/2)-gate_q(a, plateau+band/2)
    high = gate_q(b, plateau+band/2)-gate_q(a, plateau-band/2)
    worst = 0.
    for duration, hd in zip(slew_durations(r), (6.,4.)):
        centre = rg*central/hd
        minimum, maximum = rg*low/(hd+band/2), rg*high/(hd-band/2)
        diff = duration-centre
        bound = maximum-centre if diff >= 0 else centre-minimum
        worst = finite_max(worst, abs(diff)/bound)
    return worst, 1.


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
