"""SI conversion, temperature interpolation, sampling and synthetic class records."""

from tests.support.numeric import finite_max
from .checks import error, run
from copy import deepcopy
import json
from pathlib import Path
import math

import numpy as np
import pwlsim as P
import pwlx.devices
from pwlx.devices import (add_capacitor, add_diode, add_mosfet, add_transformer, capacitor_parameters,
                          magnetic_curve, magnetic_loop, mosfet_parameters,
                          read_parameters, rectifier_parameters, snap_recovery)


def record(name):
    path = Path(pwlx.devices.__file__).resolve().parent/"examples"/(name+".json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_temperature_and_tolerance_vector():
    """At 62.5°C the Ron multiplier is (1+1.48)/2. Lower/upper limits scale
    in the same units. A sampled hot resistance changes a voltage-divider current.
    """
    source = record("nmos")
    untouched = deepcopy(source)
    nominal = read_parameters(source, temperature_c=62.5)
    x = nominal.vector()
    j = x.names.index("ron")
    assert x.units[j] == "ohm" and "invented" in x.sources[j] and nominal.synthetic
    want = 1.24e-3*np.array([36., 30., 44.])
    measured = [x.values[j], x.lower[j], x.upper[j]]
    samples = dict(zip(x.names, x.values))
    samples["ron"] = x.upper[j]
    sample = read_parameters(source, temperature_c=62.5, sample=samples)
    c = P.Circuit()
    c.V("v", "p", 0, 5.)
    c.R("r", "p", "d", 1.)
    add_mosfet(c, "Q", "d", 0, gate="g", **mosfet_parameters(sample, level=1, segments=2))
    r = P.Simulator(c, 1e-3, {"g": 1}).transient(1e-3)
    assert source == untouched and sample.vector().names == x.names
    return finite_max(error(measured, want, want), error(r.avg("Q.i"), 5/(1+44*1.24e-3))), 1e-12


def test_record_charge_and_temperature():
    """Integrate differential C(V) explicitly after applying each temperature factor.
    The fitted CQ retains end charge at both voltage polarities.
    """
    source = record("ceramic")
    p = read_parameters(source, temperature_c=62.5)
    data = capacitor_parameters(p, segments=3)
    v = np.array([0, 1, 3, 6, 12, 20])
    c = np.array([4.7, 4.6, 4.25, 3.25, 2.05, 1.4])*1e-6
    factor = 1 + (np.array([.90, .91, .92, .94, .97, .99])-1)/2
    charge = np.trapz(c*factor, v)
    nominal = read_parameters(source).vector()
    hot = p.vector()
    j = hot.names.index("capacitance[2]")
    assert hot.units[j] == "F" and hot.names == nominal.names
    return finite_max(error(data["capacitance"].q([-20, 20]), [-charge, charge]), error(data["esl"], 1.1e-9),
               error(hot.values[j], nominal.values[j]*.96)), 1e-12


def test_class_record_models():
    """Check source-unit endpoints against Ampère/Faraday laws, ramp charge and the
    integral of the measured Coss (when gate and source are tied).
    """
    magnetic = read_parameters(record("magnetic"))
    mag = magnetic_curve(magnetic, segments=3)
    loop = magnetic_loop(magnetic, segments=4)
    # Positive half-loop trapezoids, reflected about B=0. The values are the full H separation.
    expected_loss = 2*.046*34e-6*(.12*(40+36)/2+.12*(36+24)/2+.07*(24+4)/2)
    flux = 18*34e-6*.333
    current = (.046*700+110e-6*.333/(4e-7*np.pi))/18
    diode = rectifier_parameters(read_parameters(record("rectifier")), segments=3)
    recovery = snap_recovery(diode["law"].tau, 4., 1e8)
    simple = rectifier_parameters(read_parameters(record("schottky")), segments=4)
    assert simple["law"].tau is None
    p = read_parameters(record("nmos"))
    pars = mosfet_parameters(p, level=3, segments=4)
    co = np.array([3600, 3140, 2210, 1300, 770, 530, 410])*1e-12
    q = np.trapz(co, [0, .5, 2, 6, 16, 32, 60])
    return finite_max(error(mag.current_at(flux), current), error(mag.flux(current), flux),
               error(recovery.qrr, 28.8e-9), error(pars["caps"].output_curve().q(60), q),
               error(pars["source_inductance"], 1.2e-9), error(loop.cycle_joules, expected_loss)), 1e-12


def test_correlated_curve_tolerance():
    """A common uniform ±10% multiplier on the synthetic Coss samples gives
    σ(Qmax)=0.1 Qnom/sqrt(3). Three-point quadrature is exact for its first
    two moments. Assemble each model from sampled, named SI coordinates.
    """
    data = record("nmos")
    p = read_parameters(data)
    x = p.vector()
    var = [j for j, n in enumerate(x.names) if n.startswith("coss[")]
    qnom = np.trapz(p.value("coss","F"), p.value("vds","V"))
    points, weights = np.polynomial.legendre.leggauss(3)
    q = []
    for z in points:
        sample = {x.names[k]: x.values[k]+z*(x.upper[k]-x.lower[k])/2 for k in var}
        cs = mosfet_parameters(read_parameters(data,sample=sample), level=2, segments=3)["caps"]
        q.append(cs.output_curve().q(60.))
    mean = np.dot(weights,q)/2
    sigma = math.sqrt(np.dot(weights,(np.array(q)-mean)**2)/2)
    return finite_max(error(mean,qnom), error(sigma,.1*qnom/math.sqrt(3.))), 1e-12


def test_unit_symbols_and_boundaries():
    """SI spellings scale a 2 µF capacitor, 60 mΩ resistance, 1.5 mm² area
    and 3 A/µs slew correctly. Dimension mismatch and out-of-range calibration
    are detected before either value enters a model.
    """
    fields = {n:dict(value=v, unit=u, source="synthetic dimensional reference") for n, v, u in
              (("c",2,"µF"),("r",60,"mΩ"),("a",1.5,"mm²"),("s",3,"A/μs"))}
    p = read_parameters({"class": "example", "synthetic": True, "parameters": fields})
    want = [2e-6,.06,1.5e-6,3e6]
    actual = [p.value(k,u) for k,u in (("c","F"),("r","ohm"),("a","m2"),("s","A/s"))]
    for call in (lambda:p.value("r","H"), lambda:read_parameters(record("nmos"), temperature_c=160.)):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid dimension or calibration range accepted")
    return error(actual,want,want), 1e-12


def test_synthetic_semiconductor_circuits():
    """The hot electrical-gate MOS fixture settles to V/(Rload+Ron(T)) and the
    two rectifier classes settle to Vf+rd I. Their terminal work accounts for
    carrier-relaxation loss, charge storage and the optional package inductance.
    """
    p = read_parameters(record("nmos"),temperature_c=75.)
    args = mosfet_parameters(p,level=3,segments=4)
    c = P.Circuit()
    c.V("v","b",0,12.)
    c.R("load","b","d",6.)
    c.V("gate","drive",0,10.)
    ctl = add_mosfet(c,"Q","d",0,gate_pin="drive",vds0=12.,**args)
    sim = P.Simulator(c,1.4e-6,ctl.initial,steps=110,tol_event=1e-20)
    ctl.attach(sim)
    r = sim.transient(1.4e-6)
    # 75 °C lies two thirds of the way from 25 °C to the 1.48 factor at 100 °C.
    want = 12/(6+.036*(1+.48*2/3))
    worst = finite_max(error(r.value("load.i","end"),want), error(r.value("Q.gs.v","end"),10.), r.balance()["rel"])
    for part, drop in (("rectifier",1.1),("schottky",.7)):
        p = read_parameters(record(part))
        args = rectifier_parameters(p,segments=4)
        c = P.Circuit()
        c.I("source",0,"a",4.)
        add_diode(c,"d","a",0,**args)
        r = P.Simulator(c,2e-6,steps=100,tol_event=1e-19).transient(2e-6)
        assert not r.info["start_jumps"]
        worst = finite_max(worst,error(r.value("v(a)","end"),drop),r.balance()["rel"])
    return worst, 1e-9


def test_synthetic_passive_circuits():
    """Independently fit the measured ceramic ESR by an unconstrained SVD (all
    three coefficients positive). The magnetic record's terminal loop work must
    equal material volume times its digitized H–B area.
    """
    p = read_parameters(record("ceramic"))
    args = capacitor_parameters(p,segments=3)
    c = P.Circuit()
    c.V("v","p",0,0.)
    add_capacitor(c,"x","p",0,**args)
    measured_f, measured_r = p.value("frequency","Hz"), p.value("esr","ohm")
    a = np.column_stack((np.ones_like(measured_f),1/(1+(measured_f/2e3)**2),1/(1+(8e5/measured_f)**2)))
    coeff = np.linalg.lstsq(a/measured_r[:,None],np.ones_like(measured_r),rcond=None)[0]
    assert np.all(coeff > 0)
    end = min(x for x in args["capacitance"].voltage if x > 0)
    values, grid = p.value("capacitance","F"), p.value("voltage","V")
    mask = grid <= end
    c0 = np.trapz(values[mask],grid[mask])/end
    f = np.geomspace(200,5e6,37)
    jw = 2j*np.pi*f
    z = coeff[0]+coeff[1]/(1+1j*f/2e3)+coeff[2]/(1+8e5/(1j*f))+jw*1.1e-9+1/(jw*c0)
    ac = P.ac_analysis(c,f,{"v":1})
    worst = error(ac.zin("v"),z,abs(z))

    p = read_parameters(record("magnetic"))
    fit = magnetic_loop(p,segments=4)
    b = p.value("loop_b","T")
    dt = 30e-6
    supply = 18*34e-6*(b[-1]-b[0])/dt
    c = P.Circuit()
    c.V("bus","p",0,supply)
    xf = add_transformer(c,"T",[("p",0,18),("s",0,9)],magnetizing=fit.curve,leakage=[0,0],
                         hysteresis=fit.coercive,remanence=fit.relative_linkage(b[0]))
    sim = P.Simulator(c,dt,xf.controls.initial,tol_event=1e-20)
    xf.controls.attach(sim)
    up = sim.transient(dt)
    c.set("bus",-supply)
    down = sim.transient(2*dt,t0=dt,x0=up.x1,key0=up.final_key,gv0=up.final_gv,
                         pending0=up.final_pending,suppress0=up.final_suppress)
    ref = .046*34e-6*np.trapz(p.value("loop_h_up","A/m")-p.value("loop_h_down","A/m"),b)
    return finite_max(worst,error(-up.energy("bus")-down.energy("bus"),ref),
               error(xf.loss.joules(up)+xf.loss.joules(down),ref)), 1e-9


if __name__ == "__main__":
    raise SystemExit(int(bool(run(globals()))))
