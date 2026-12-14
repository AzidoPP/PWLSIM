"""Magnetic reference solutions from Ampère's law, Faraday's law and port impedance."""

from tests.support.numeric import finite_max, finite_min
from .checks import error, run
from itertools import combinations
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import pwlsim as P
from pwlx.devices import (CoerciveLoop, DiodeLaw, FluxCurve, add_cantilever, add_coupled, add_diode, add_hysteresis,
                          add_saturating_inductor, add_transformer, cantilever_parameters,
                          effective_permeability, fit_bh, fit_winding_matrix, leakage_matrix)


def square_source(c, voltage, period):
    c.V("pos", "p", 0, voltage)
    c.V("neg", "m", 0, -voltage)
    c.SW("up", "p", "out", 0, math.inf, "up")
    c.SW("down", "m", "out", 0, math.inf, "down")
    return P.halfbridge(period, names=("up", "down"))


def test_gapped_bh_knee():
    """Ampère's law yields L=N² A/(l/(μ0 μr)+g/μ0) and ik=(Hk*l+Bk*g/μ0)/N."""
    mu0, mu_initial, mu_sat = 4*np.pi*1e-7, 1100., 12.
    h = np.array([0., 20., 50., 110., 150., 200., 350., 600., 850.])
    b = mu0*(mu_initial*np.minimum(h, 150.) + mu_sat*np.maximum(h-150., 0))
    n, area, length = 22, 32e-6, .047
    worst = 0.
    for gap in (0., 75e-6, 300e-6):
        curve = fit_bh(h, b, turns=n, area=area, length=length, gap=gap, segments=2)
        expected = [n*n*area*mu0/(length/u+gap) for u in (mu_initial, mu_sat)]
        ik = 150*(length+mu_initial*gap)/n
        worst = finite_max(worst, error(curve.inductances, expected, expected), error(curve.current[1], ik),
                    error(effective_permeability(mu_initial, length, gap), mu_initial*length/(length+mu_initial*gap)))
    return worst, 1e-12


def test_incremental_winding_impedance():
    """At a DC current away from a knee, Z=jw*dλ/di. At a knee the one-sided
    bias direction selects the physical incremental slope. A line sampled on an
    irregular grid has one dynamic state and zero threshold crossings.
    """
    curve = FluxCurve([0., 1., 2., 4.], np.array([0., 100., 140., 156.])*1e-6)
    f = np.array([310., 25e3, 1e6])
    worst = 0.
    for bias, direction, expected in ((0., 0, 100), (.9, 0, 100), (1., 1, 40), (-1., 1, 100),
                                     (1., -1, 100), (-1., -1, 40), (-1.5, 0, 40), (3., 0, 8)):
        c = P.Circuit()
        w = add_saturating_inductor(c, "l", "p", 0, curve, i0=bias, direction_at_knee=direction)
        c.V("v", "p", 0, 0)
        z = P.ac_analysis(c, f, {"v": 1}, states=w.controls.initial).zin("v")
        ref = 2j*np.pi*f*expected*1e-6
        worst = finite_max(worst, error(z, ref, abs(ref)))
    grid = np.r_[0., np.geomspace(.01, 4., 8)]
    c = P.Circuit()
    w = add_saturating_inductor(c, "l", "p", 0, FluxCurve(grid, grid*83e-6))
    c.V("v", "p", 0, 3.)
    sim = P.Simulator(c, 100e-6)
    r = sim.transient(100e-6)
    assert len(sim.state_names) == 1 and not w.controls.crossings and not r.events
    return finite_max(worst, error(r.value(w.current, "end"), 3*100e-6/83e-6)), 1e-12


def test_signed_bh_winding():
    """Two polarity-dependent B-H knees. For each B(t)=B0+Vt/(NA), Ampère gives
    i=[l H(B)+g B/μ0]/N. Energy is A*l*∫H dB + A*g*B²/(2μ0).
    """
    mu0, n, area, length, gap = 4*np.pi*1e-7, 15., 50e-6, .04, 100e-6
    h = np.array([-450.,-200.,-110.,-25.,0.,35.,170.,310.,600.])
    def params(x):
        return np.where(x < 0, 850., 1350.), np.where(x < 0, 15., 26.), np.where(x < 0, 110., 170.)
    def field_to_b(x):
        mu, sat, knee = params(x)
        return np.sign(x)*mu0*(mu*np.minimum(abs(x), knee)+sat*np.maximum(abs(x)-knee, 0.))
    def ampere(b):
        mu, sat, knee = params(b)
        bk = mu0*mu*knee
        field = np.sign(b)*(np.minimum(abs(b), bk)/(mu0*mu)+np.maximum(abs(b)-bk,0.)/(mu0*sat))
        return (length*field+gap*b/mu0)/n
    def joules(b):
        mu, sat, knee = params(b)
        bk = mu0*mu*knee
        excess = finite_max(abs(b)-bk, 0.)
        density = finite_min(abs(b), bk)**2/(2*mu0*mu)+excess*knee+excess**2/(2*mu0*sat)
        return area*(length*density+gap*b*b/(2*mu0))
    curve = fit_bh(h, field_to_b(h), turns=n, area=area, length=length, gap=gap, segments=4)
    b0, b1 = field_to_b(-200.), field_to_b(310.)
    end, voltage = 40e-6, (b1-b0)*n*area/40e-6
    c = P.Circuit()
    c.V("v", "a", 0, voltage)
    w = add_saturating_inductor(c, "l", "a", 0, curve, i0=ampere(b0))
    sim = P.Simulator(c, end, w.controls.initial, tol_event=1e-20)
    w.controls.attach(sim)
    r = sim.transient(end)
    t, current = r.samples(w.current)
    assert not r.info["start_jumps"] and len(curve.current) == 5
    return finite_max(error(current, ampere(b0+voltage*t/(n*area))), error(curve.energy(ampere(b0)), joules(b0)),
               error(r.stored_energy()-w.bias_energy, joules(b1)),
               error(-r.energy("v"), joules(b1)-joules(b0))), 1e-10


def test_square_voltage_saturation():
    """λ(t)=λ0+V min(t,T-t); invert the three straight B-H segments by hand.
    W(i)=∫i dλ, or the sum of the energy changes on each incremental inductance.
    """
    period, v, i0 = 100e-6, 6., -2.875
    curve = FluxCurve([0, 1.25, 2.5, 5.], np.array([0, 100, 140, 160])*1e-6)
    c = P.Circuit()
    gates = square_source(c, v, period)
    winding = add_saturating_inductor(c, "L", "out", 0, curve, i0=i0)
    sim = P.Simulator(c, period, {**gates, **winding.controls.initial}, tol_event=1e-19)
    winding.controls.attach(sim)
    r = sim.transient(period, nsamp=160)
    t, actual = r.samples(winding.current)
    flux = -143e-6 + v*np.minimum(t, period-t)
    f = np.abs(flux)
    predicted = np.sign(flux)*np.select([f <= 100e-6, f <= 140e-6],
        [f/80e-6, 1.25+(f-100e-6)/32e-6], default=2.5+(f-140e-6)/8e-6)
    w0 = .5*(80e-6*1.25**2 + 32e-6*(2.5**2-1.25**2) + 8e-6*(i0**2-2.5**2))
    assert not r.info["start_jumps"]
    return finite_max(error(actual, predicted), error(r.stored_energy(), w0), error(curve.energy(i0), w0),
               abs(r.integral_prod(winding.voltage, winding.current))/w0), 1e-10


def test_boost_knee():
    """A 6 V, 12 µs boost on-time adds 72 µWb·turn. Starting at 40 µWb·turn,
    the final 32 µWb·turn see 8 µH, giving i_pk=1+32/8=5 A.
    Reverse leakage dissipates Vo²/Roff for half the cycle.
    """
    c = P.Circuit()
    c.V("in", "i", 0, 6)
    c.V("out", "o", 0, 12)
    c.SW("sw", "n", 0, 0, math.inf, "g")
    add_diode(c, "d", "n", "o", DiodeLaw(0, 0, 1e6))
    core = FluxCurve([0, 1, 6], [0, 80e-6, 120e-6])
    w = add_saturating_inductor(c, "L", "i", "n", core, i0=.5)
    sim = P.Simulator(c, 24e-6, {"g": [(0, 12e-6)], **w.controls.initial}, tol_event=1e-19)
    w.controls.attach(sim)
    r = sim.transient(24e-6)
    return finite_max(error(r.peak(w.current)["max"], 5.), error(r.value(w.current, "end"), .5),
               error(r.power("d"), .5*12**2/1e6), r.balance()["rel"]), 1e-11


def test_periodic_saturating_winding():
    """In a square-driven series RL orbit, i starts at −Ip and reaches +Ip in
    T/2. Each segment contributes (L/R) log[(V−Ra)/(V−Rb)] seconds.
    Integrating i²*L/(V−Ri) gives its independent copper-loss reference.
    """
    period, v, resistance = 100e-6, 5., 2.
    def intervals(i):
        pts = [-i, *[k for k in (-1., 1.) if -i < k < i], i]
        return [(a, b, 60e-6 if abs((a+b)/2) < 1. else 10e-6) for a, b in zip(pts[:-1], pts[1:])]
    def half_period(i):
        return sum(l/resistance*math.log((v-resistance*a)/(v-resistance*b)) for a, b, l in intervals(i))
    peak = brentq(lambda i: half_period(i)-period/2, 0., np.nextafter(v/resistance, 0.), xtol=1e-15)
    p = 2*resistance/period*sum(quad(lambda i: i*i*l/(v-resistance*i), a, b, epsabs=1e-16)[0]
                                for a, b, l in intervals(peak))
    c = P.Circuit()
    g = square_source(c, v, period)
    c.R("copper", "out", "a", resistance)
    w = add_saturating_inductor(c, "l", "a", 0, FluxCurve([0,1,3], [0,60e-6,80e-6]))
    sim = P.Simulator(c, period, {**g, **w.controls.initial}, steps=64, tol_event=1e-18)
    w.controls.attach(sim)
    r = sim.steady_state(tol=1e-11, n_init=6, max_iter=20)
    return finite_max(error(r.value(w.current, "start"), -peak), error(r.peak(w.current)["max"], peak),
               error(r.power("copper"), p), r.balance()["rel"]), 1e-10


def test_general_reversible_slopes():
    """A permeability maximum gives differential L=2,5,3 H. Off-centre windows
    carry constant bias energy. Subtracting that offset recovers ∫i dλ.
    """
    c = P.Circuit()
    c.V("v", "p", 0, 5.)
    curve = FluxCurve([0, 1, 2, 3], [0, 2, 7, 10])
    winding = add_saturating_inductor(c, "L", "p", 0, curve, i0=-2.5)
    sim = P.Simulator(c, 4., winding.controls.initial, tol_event=1e-14)
    winding.controls.attach(sim)
    r = sim.transient(4.)
    t, i = r.samples(winding.current)
    linkage = -8.5+5*t
    f = np.abs(linkage)
    ref = np.sign(linkage)*np.select([f < 2, f < 7], [f/2, 1+(f-2)/5], default=2+(f-7)/3)
    final = 2+(11.5-7)/3
    work = 1+5*(4-1)/2+3*(final**2-4)/2
    return finite_max(error(i, ref), error(r.stored_energy()-winding.bias_energy, work),
               error(r.value("L.i", "end"), final)), 1e-10


def test_hysteresis_loop_area():
    """A coercive current Ic changes sign at a voltage reversal; ∮i dλ=2 Ic Δλ.
    Two drive frequencies with equal voltage-time area must dissipate the same J/cycle.
    """
    target, low, high = 80e-6, -100e-6, 100e-6
    loop = CoerciveLoop.from_cycle_loss(target, low, high)
    curve = FluxCurve([0., 1., 3.], [0., 70e-6, 110e-6])
    worst = 0.
    for period in (50e-6, 200e-6):
        v = 2*(high-low)/period
        c = P.Circuit()
        gates = square_source(c, v, period)
        c.V("sense", "out", "port", 0)
        winding = add_saturating_inductor(c, "mag", "port", 0, curve, i0=-2.5)
        loss = add_hysteresis(c, "core", "port", 0, loop)
        sim = P.Simulator(c, period, {**gates, **winding.controls.initial}, tol_event=1e-19)
        winding.controls.attach(sim)
        r = sim.transient(period, nsamp=101)
        t, coercive = r.samples("sense.i - mag.i")
        expected = np.where(t < period/2, .2, -.2)
        worst = finite_max(worst, error(coercive, expected), error(r.energy(loss), target),
                    error(r.integral_prod("v(port)", "sense.i"), target))
    return worst, 1e-10


def test_transformer_remanent_inrush():
    """An open secondary leaves i_primary=i_rev(λr+Vt)+Ic on the rising branch.
    At the positive remanent linkage, a descending branch has zero terminal current.
    The positive volt-seconds push that core through its knee and amplify peak current.
    """
    curve = FluxCurve([0., 1., 5.], [0., 80e-6, 112e-6])
    worst = 0.
    for residual in (-20e-6, 0., 20e-6):
        c = P.Circuit()
        c.V("v", "p", 0, 4.)
        xf = add_transformer(c, "xf", [("p", 0, 10), ("s", 0, -6)], magnetizing=curve,
                             leakage=[0, 0], remanence=residual, hysteresis=CoerciveLoop(.25))
        sim = P.Simulator(c, 20e-6, xf.magnetizing.controls.initial, tol_event=1e-20)
        xf.magnetizing.controls.attach(sim)
        r = sim.transient(20e-6)
        final = residual + 80e-6
        peak = (final/80e-6 if final <= 80e-6 else 1+(final-80e-6)/8e-6)+.25
        worst = finite_max(worst, error(-r.value("v.i", "end"), peak), error(r.avg("v(s)"), -2.4),
                    error(r.energy(xf.core_loss), .25*4*20e-6))
    return worst, 1e-10


def test_multiwinding_impedances():
    """Eliminating short-circuit winding currents gives Leq=Lii-LiS LSS^-1 LSi.
    All other secondaries are open. Open voltage ratios are Lji/Lii. One physical
    leakage branch joins each pair in this synthetic extended cantilever.
    """
    n = np.diag([1., -1.7, .65])
    h = np.diag([1/300e-6, 0, 0])
    for i, j, l in ((0, 1, 18e-6), (0, 2, 24e-6), (1, 2, 50e-6)):
        b = np.eye(3)[i]-np.eye(3)[j]
        h += np.outer(b, b)/l
    m = n @ np.linalg.inv(h) @ n
    pins = [("a", 0), ("b", 0), ("c", 0)]
    f = np.array([120., 14e3, 2e6])
    worst = 0.
    for builder in (add_coupled, add_cantilever):
        for port in range(3):
            rest = [i for i in range(3) if i != port]
            for count in range(3):
                for shorted in combinations(rest, count):
                    c = P.Circuit()
                    builder(c, "w", pins, m)
                    c.V("drive", *pins[port], 0)
                    for k in shorted:
                        c.R(f"short{k}", *pins[k], 0)
                    r = P.ac_analysis(c, f, {"drive": 1})
                    eq = m[port, port]
                    if shorted:
                        s = list(shorted)
                        eq -= m[port, s] @ np.linalg.solve(m[np.ix_(s, s)], m[s, port])
                    else:
                        for k in rest:
                            worst = finite_max(worst, error(r.v(pins[k][0]), m[k, port]/eq))
                    z = 2j*np.pi*f*eq
                    worst = finite_max(worst, error(r.zin("drive"), z, abs(z)))
    p = cantilever_parameters(m)
    return finite_max(worst, error(p.turns, [1., -1.7, .65]), error(p.magnetizing, 300e-6),
               error([v for i, j, v in p.leakage_links], np.array([18, 24, 50])*1e-6)), 1e-12


def test_leakage_magnetizing_transformer():
    """A primary series leakage feeds Lm in parallel with a shorted secondary leakage
    referred by n². The tertiary is open. With both open, the primary sees Lp+Lm.
    """
    turns = [5., -10., 8.]
    leak = [3e-6, 18e-6, 9e-6]
    lm = 130e-6
    m = leakage_matrix(lm, turns, leak)
    expected = lm*np.array([[1., -2., 1.6], [-2., 4., -3.2], [1.6, -3.2, 2.56]]) + np.diag(leak)
    worst = error(m, expected)
    for short in (False, True):
        c = P.Circuit()
        add_transformer(c, "T", [(n, 0, t) for n, t in zip("abc", turns)], magnetizing=lm, leakage=leak)
        c.V("drive", "a", 0, 0)
        if short:
            c.R("short", "b", 0, 0)
        f = 50e3
        r = P.ac_analysis(c, f, {"drive": 1})
        eq = leak[0] + (1/(1/lm + 4/leak[1]) if short else lm)
        worst = finite_max(worst, error(r.zin("drive"), 2j*np.pi*f*eq))
    return worst, 1e-12


def test_coupled_initial_flux_and_energy():
    """Constant winding voltages give i=i0+t*L^-1*v. Total energy is iᵀLi/2.
    Exercise all initial currents and signed turns of the cantilever and K forms.
    """
    m = leakage_matrix(100e-6, [1., -2., .6], [7e-6, 15e-6, 5e-6])
    i0 = np.array([.7, -.3, 1.2])
    voltages = np.array([2., .7, -1.3])
    period = 4e-6
    final = i0 + period*np.linalg.solve(m, voltages)
    target = np.array([.5*i@m@i for i in (i0, final)])
    worst = 0.
    for build in (add_coupled, add_cantilever):
        c = P.Circuit()
        build(c, "T", [(n,0) for n in "abc"], m, currents=i0)
        for pin, value in zip("abc", voltages):
            c.V(pin, pin, 0, value)
        r = P.Simulator(c, period).transient(period)
        assert not r.info["start_jumps"]
        actual = [-r.value(n+".i", "end") for n in "abc"]
        energies = [r.stored_energy(which=side) for side in ("start", "end")]
        worst = finite_max(worst, error(actual, final), error(energies, target), r.balance()["rel"])
    return worst, 1e-12


def test_cantilever_domain():
    """For L23<L21*L13/L11 a positive mutual matrix can require a negative
    referred leakage link. K still realizes its open-circuit ratio. An exactly
    singular inductance matrix must be rejected before stamping any windings.
    """
    m = np.array([[1.,.5,.5], [.5,1.,.1], [.5,.1,1.]])*1e-3
    c = P.Circuit()
    pins = [(n,0) for n in "abc"]
    try:
        add_cantilever(c, "T", pins, m)
    except ValueError as exc:
        assert "negative" in str(exc) and not c.elements
    else:
        raise AssertionError("this particular cantilever needs a negative branch")
    for l in (1., 39e-6):
        try:
            add_coupled(c, "bad", pins[:2], np.full((2,2), l))
        except ValueError:
            assert not c.elements
        else:
            raise AssertionError("a rank-one coupled matrix needs the ideal XF realization")
    add_coupled(c, "T", pins, m)
    c.V("v", "a", 0, 1)
    ac = P.ac_analysis(c, 2e3, {"v": 1})
    return error([ac.v("b")[0], ac.v("c")[0]], [.5,.5]), 1e-12


def test_winding_measurement_fit():
    """With secondary j shorted, L_i,short=Lii−Mij²/Ljj. Recover three signed
    mutual terms, then independently solve the complex two-load secondary system.
    Reciprocal measurements with noise obey the two-point relative LS condition.
    """
    diag = np.array([100.,280.,52.])*1e-6
    k = np.array([[1.,-.75,.55],[-.75,1.,-.4],[.55,-.4,1.]])
    matrix = k*np.sqrt(np.outer(diag,diag))
    short = [(i,j,diag[i]-matrix[i,j]**2/diag[j],np.sign(k[i,j])) for i in range(3) for j in range(3) if i != j]
    fit = fit_winding_matrix(diag, short)
    c = P.Circuit()
    add_coupled(c,"T",[(p,0) for p in "abc"],fit.matrix)
    c.V("v","a",0,0.)
    c.R("load_b","b",0,12.)
    c.R("load_c","c",0,17.)
    w = 2*np.pi*np.array([700.,15e3,1e6])
    z = np.array([1j*s*diag[0]+s*s*matrix[0,1:]@np.linalg.solve(np.diag([12.,17.])+1j*s*matrix[1:,1:],
                                                                 matrix[1:,0]) for s in w])
    ac = P.ac_analysis(c,w/(2*np.pi),{"v":1})
    noisy = fit_winding_matrix(diag[:2], [(0,1,.18*diag[0],-1),(1,0,.22*diag[1],-1)])
    predicted = (1/.18+1/.22)/(1/.18**2+1/.22**2)
    err = predicted/np.array([.18,.22])-1
    return finite_max(error(fit.matrix,matrix), error(ac.zin("v"),z,abs(z)), fit.max_relative,
               error(noisy.max_relative,finite_max(abs(err))), error(noisy.rms_relative,np.sqrt(np.mean(err**2)))), 1e-12


def test_sparse_multiwinding_ports():
    """Build a known sparse referred leakage graph. Every loaded driving point
    is n_i²*(H/jw+diag(n_j²/R_j))⁻¹_ii, where the driven port has no load.
    Signed transfer voltages test polarity. Check 2, 4 and 6 windings.
    """
    worst = 0.
    for size in (2,4,6):
        n = np.array([1.,-.65,1.7,-2.1,.8,-1.3])[:size]
        loads = np.array([5.,13.,8.,21.,17.,9.])[:size]
        h = np.zeros((size,size))
        h[0,0] = 1/180e-6
        for k in range(1,size):
            branch = np.eye(size)[k-1]-np.eye(size)[k]
            h += np.outer(branch,branch)/((4+2*k)*1e-6)
        m = np.diag(n)@np.linalg.inv(h)@np.diag(n)
        pins = [(f"p{k}",0) for k in range(size)]
        f = np.array([500., 25e3, 1.7e6])
        for i in range(size):
            c = P.Circuit()
            fit = add_cantilever(c,"T",pins,m)
            assert len(fit.leakage_links) == size-1
            c.V("source",*pins[i],0)
            for j,(p,_) in enumerate(pins):
                if j != i:
                    c.R(f"load{j}",p,0,loads[j])
            ac = P.ac_analysis(c,f,{"source":1})
            g = n*n/loads
            g[i] = 0.
            for k, hz in enumerate(f):
                col = np.linalg.solve(h/(2j*np.pi*hz)+np.diag(g), np.eye(size)[i])
                z = n[i]**2*col[i]
                voltages = n*col/(n[i]*col[i])
                worst = finite_max(worst,error(ac.zin("source")[k],z),
                            error([ac.v(p)[k] for p,_ in pins],voltages))
    return worst, 1e-11


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
