"""Independent large-signal superperiod shooting with continuously varying carrier inputs."""

from tests.support.numeric import finite_max
from ._support import np, run
from ._converters import DUTY, T, VG, converter, fields, reference
from pwlx.smallsignal import Edge, Source, linearize
from scipy.linalg import expm
from scipy.optimize import brentq


def superperiod(kind, load, dcm, parameter, amplitude, numerator, cycles, y_seed):
    """Integrate the two KVL states plus an independent cosine/sine oscillator and
    a constant. A natural duty command moves the edge by T*a*cos(w*t_edge).
    A natural DCM zero removes the inductor current until the next clock."""
    omega = 2*np.pi*numerator/(cycles*T)
    on, off = fields(kind, load)
    idle = off.copy()
    idle[0] = 0.
    idle[1, 0] = 0.
    def augment(matrix):
        a = np.zeros((5, 5))
        a[:3, :3] = matrix
        if parameter == "line":
            a[:2, 3] = amplitude*matrix[:2, 2]/VG
        a[3, 4], a[4, 3] = -omega, omega
        return a
    on, off, idle = (augment(a) for a in (on, off, idle))
    phases = []
    for k in range(cycles):
        duty = DUTY
        if parameter == "duty":
            duty = brentq(lambda d: d-DUTY-amplitude*np.cos(omega*T*(k+d)),
                          DUTY-2*abs(amplitude), DUTY+2*abs(amplitude), xtol=2e-15)
        phases.append((duty*T, expm(on*duty*T), expm(off*(1-duty)*T)))

    def initial(x):
        return np.r_[x, 1., 1., 0.]

    def propagate(x, record=False):
        z = initial(x)
        records = []
        for h, ea, eb in phases:
            if record:
                records.append((on, h, z))
            edge = ea @ z
            if dcm:
                h2 = brentq(lambda u: (expm(off*(u*T)) @ edge)[0], 0., 1-h/T, xtol=2e-15)*T
                zero = expm(off*h2) @ edge
                zero[0] = 0.
                if record:
                    records.extend(((off, h2, edge), (idle, T-h-h2, zero)))
                z = expm(idle*(T-h-h2)) @ zero
            else:
                if record:
                    records.append((off, T-h, edge))
                z = eb @ edge
        return z[:2], records

    if dcm:
        v = brentq(lambda v0: propagate([0., v0])[0][1]-v0, .95*y_seed, 1.05*y_seed, xtol=2e-14)
        x = [0., v]
    else:
        whole = np.eye(5)
        for _, ea, eb in phases:
            whole = eb @ ea @ whole
        x = np.linalg.solve(np.eye(2)-whole[:2, :2], whole[:2, 2:] @ [1., 1., 0.])
    end, records = propagate(x, record=True)
    assert np.max(abs(end-x)) < 2e-9
    return records


def correlate(records, frequencies, cycles, order=12):
    """Independent Gaussian time-domain correlation of actual large-signal i and v."""
    t, weights = np.polynomial.legendre.leggauss(order)
    result = np.zeros((len(frequencies), 2), complex)
    start = 0.
    for matrix, h, z in records:
        for abscissa, weight in zip(t, weights):
            local = h*(abscissa+1)/2
            state = (expm(matrix*local) @ z)[:2]
            ph = np.exp(-2j*np.pi*frequencies*(start+local))
            result += weight*h/(cycles*T)*np.outer(ph, state)
        start += h
    return result


def test_nonlinear_switched_cell_spectra():
    """Shoot nonlinear CCM and DCM buck, boost and inverting cells over a complete
    coherent superperiod with true sinusoidal line excitation or implicit PWM timing.
    Compare fundamental and signed sidebands before/after halving the physical amplitude."""
    worst = raw = quadrature = 0.
    for ic, kind in enumerate(("buck", "boost", "buck-boost")):
        for dcm, load in ((False, 2.4), (True, 100.)):
            x, _, _ = reference(kind, load, dcm)
            sim = converter(kind, load, dcm=dcm)
            orbit = sim.steady_state(x0=x, n_init=0, tol=1e-10, nsamp=2)
            model = linearize(orbit, {"duty": Edge(DUTY, T), "line": Source("Vg")},
                              {"i": "L.i", "v": "C.v"})
            number, count = ((5, 11) if ic % 2 == int(dcm) else (13, 11))
            f = number/(count*T)
            orders = np.array([-1, 0, 1])
            bands = model.sidebands(f, orders)
            for j, (name, amp) in enumerate((("duty", .0008), ("line", .02))):
                target = np.array([bands[k][:, j] for k in orders])
                gains = []
                for a in (amp, amp/2):
                    signs = []
                    for signed in (a, -a):
                        records = superperiod(kind, load, dcm, name, signed, number, count, x[1])
                        measured = correlate(records, f+orders/T, count)
                        signs.append(measured)
                        if ic == 0 and dcm and signed == amp:
                            accurate = correlate(records, f+orders/T, count, order=16)
                            quadrature = finite_max(quadrature, np.max(abs(accurate-measured))/amp)
                    gains.append((signs[0]-signs[1])/(2*a))
                # Normalize current and voltage independently across their three spectral lines.
                scale = np.max(abs(target), axis=0)
                raw = finite_max(raw, np.max(abs(gains[-1]-target)/scale))
                worst = finite_max(worst, np.max(abs((4*gains[1]-gains[0])/3-target)/scale))
    assert quadrature < 1e-8, quadrature
    return worst, 1e-9, f"72 complex gains, fine amplitude raw={raw:.3g}, quadrature refinement={quadrature:.3g}"


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
