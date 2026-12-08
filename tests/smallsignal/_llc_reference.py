"""Independent capacitor-filtered LLC envelope and time-domain circuit equations."""

from ._support import np
from scipy.integrate import solve_ivp
from scipy.optimize import root


LR, CR, LM, V = 22e-6, 100e-9, 110e-6, 12.


def envelope(fs, load, co, freqs):
    """Peak carrier phasors. The rectifier maps i to (4/pi) Vo i/|i|
    on the tank side and to (2/pi)|i| on the DC side. Linearize both maps."""
    omega = 2*np.pi*fs
    zseries = 1j*omega*LR + 1/(1j*omega*CR)
    rac = 8*load/np.pi**2
    zparallel = 1/(1/rac + 1/(1j*omega*LM))
    ir = (-4j*V/np.pi)/(zseries+zparallel)
    vt = ir*zparallel
    vc, im = ir/(1j*omega*CR), vt/(1j*omega*LM)
    rect = ir-im
    vo = (2/np.pi)*load*abs(rect)
    direction = np.array([rect.real, rect.imag])/abs(rect)
    axis = np.array([[0., 1.], [-1., 0.]])
    a = np.zeros((7, 7))
    i, c, m = slice(0, 2), slice(2, 4), slice(4, 6)
    for sl in (i, c, m):
        a[sl, sl] = omega*axis
    a[i, c], a[c, i] = -np.eye(2)/LR, np.eye(2)/CR
    voltage = np.zeros((2, 7))
    voltage[:, i] = 4*vo/(np.pi*abs(rect))*(np.eye(2)-np.outer(direction, direction))
    voltage[:, m], voltage[:, 6] = -voltage[:, i], 4/np.pi*direction
    a[i] -= voltage/LR
    a[m] += voltage/LM
    a[6, i], a[6, m], a[6, 6] = 2*direction/(np.pi*co), -2*direction/(np.pi*co), -1/(load*co)
    phasors = np.array([ir, vc, im])
    drive = np.r_[np.column_stack([phasors.imag, -phasors.real]).ravel()*2*np.pi, 0.]
    h = [np.linalg.solve(2j*np.pi*f*np.eye(7)-a, drive)[6] for f in freqs]
    return np.array([ir.real, vc.real, im.real, vo]), np.array(h)


def ode_cycle(x, fs, load, co, reverse, tol, *, half=False):
    """Direct KVL/KCL with both blocking branches retained. Radau integrates the clipped
    tank voltage without a diode event detector, saltation matrix or engine data."""
    y = np.r_[x, 0.]
    for applied in ([V] if half else [V, -V]):
        def field(t, state):
            ir, vc, im, vo, _ = state
            current = ir-im
            vt = np.clip(.5*reverse*current, -vo, vo)
            io = max(abs(current)-2*vo/reverse, 0.) - 2*vo/reverse
            return np.array([(applied-vc-vt)/(LR*fs), ir/(CR*fs), vt/(LM*fs),
                             (io-vo/load)/(co*fs), vo])

        sol = solve_ivp(field, [0., .5], y, method="Radau", rtol=tol, atol=.01*tol)
        if not sol.success:
            raise RuntimeError(sol.message)
        y = sol.y[:, -1]
    return y


def ode_orbit(fs, load, co, reverse, tol):
    mirror = np.array([-1., -1., -1., 1.])
    guess, _ = envelope(fs, load, co, [])
    def return_error(x):
        return ode_cycle(x, fs, load, co, reverse, tol, half=True)[:4]-mirror*x
    sol = root(return_error, guess, options={"xtol": 1e-10, "eps": 1e-7})
    if max(abs(return_error(sol.x))) > 5e-9:
        raise RuntimeError("independent half-wave orbit did not close")
    return sol.x
