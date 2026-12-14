"""High-switching-frequency limits with fixed excitation frequency and operating mode."""

from tests.support.numeric import finite_max
from ._support import np, run
from ._converters import C, DUTY, L, T, VG, converter, fields
from pwlx.smallsignal import Edge, Source, linearize


def averaged_ccm(kind, load, s):
    on, off = fields(kind, load)
    mean = DUTY*on + (1-DUTY)*off
    x = np.linalg.solve(-mean[:2, :2], mean[:2, 2])
    b = np.column_stack([((on-off) @ np.r_[x, 1.])[:2], mean[:2, 2]/VG])
    return np.linalg.solve(s*np.eye(2) - mean[:2, :2], b)[1]


def averaged_dcm(kind, load, s):
    """Triangular inductor-current area per cycle with frozen output voltage.
    I(v)=K*Vg*(Vg-v)/v (buck), K*Vg^2/(v-Vg) (boost), K*Vg^2/v
    (inverting). K=T D^2/(2L). Solve I(v)=v/R and linearize the capacitor KCL."""
    k = T*DUTY**2/(2*L)
    if kind == "buck":
        v = VG * (-k*load + np.sqrt((k*load)**2 + 4*k*load))/2
        iv, ig = -k*(VG/v)**2, k*(2*VG/v-1)
    elif kind == "boost":
        v = VG*(1+np.sqrt(1+4*k*load))/2
        iv = -k*(VG/(v-VG))**2
        ig = k*(2*VG/(v-VG)+(VG/(v-VG))**2)
    else:
        v = VG*np.sqrt(k*load)
        iv, ig = -k*(VG/v)**2, 2*k*VG/v
    return v, np.array([2*v/(load*DUTY), ig]) / (s*C + 1/load - iv)


def errors(kind, dcm):
    load = 100. if dcm else 2.4
    f = 1800.
    s = 2j*np.pi*f
    if dcm:
        v, expected = averaged_dcm(kind, load, s)
        guess = [0., v]
    else:
        expected = averaged_ccm(kind, load, s)
        guess = None
    deviations = []
    for factor in (1., .5, .25, .125):
        period = T*factor
        sim = converter(kind, load, dcm=dcm, period=period, ind=L*factor if dcm else L)
        orbit = sim.steady_state(x0=guess, n_init=0, tol=1e-10)
        model = linearize(orbit, {"duty": Edge(DUTY, period), "line": Source("Vg")}, {"out": "C.v"})
        got = model.response(f)[0]
        deviations.append(abs(got/expected-1))
    return np.array(deviations)


def test_ccm_averaging_order():
    """Cycle averaging cancels the first-order ripple in the two-state baseband model.
    At fixed L,C,R and f, halving T quarters the leading error. The ideal buck's
    constant state matrix gives exact agreement. Coarse-grid higher-order terms
    account for deviations of order T in the estimated exponent."""
    worst = 0.
    finest = 0.
    for cell in ("boost", "buck-boost"):
        e = errors(cell, False)
        worst = finite_max(worst, np.max(abs(np.log2(e[:-1]/e[1:]) - 2)))
        finest = finite_max(finest, e[-1].max())
    assert errors("buck", False).max() < 1e-12
    return worst, .04, f"target order=2, finest relative error={finest:.3g}"


def test_dcm_averaging_order():
    """Hold L/T fixed to preserve DCM as fs increases. The pulse area is computed
    with frozen v, whose within-period variation is O(T/RC), and frozen input with
    O(fT) variation. First-order convergence follows at fixed f and fixed T/L."""
    worst = 0.
    finest = 0.
    for cell in ("buck", "boost", "buck-boost"):
        e = errors(cell, True)
        worst = finite_max(worst, np.max(abs(np.log2(e[:-1]/e[1:]) - 1)))
        finest = finite_max(finest, e[-1].max())
    return worst, .04, f"target order=1, finest relative error={finest:.3g}"


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
