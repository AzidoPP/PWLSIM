"""Two-state CCM power-stage references from KVL/KCL and independent SciPy exponentials."""
import numpy as np
from scipy.linalg import expm


def affine(a, b, dt):
    m = np.zeros((len(b)+1, len(b)+1))
    m[:-1, :-1], m[:-1, -1] = a, b
    return expm(m*dt)


def close_pulse(on, off):
    product = off @ on
    x0 = np.linalg.solve(np.eye(product.shape[0]-1)-product[:-1, :-1], product[:-1, -1])
    return x0, (on @ np.r_[x0, 1])[:-1]


def boost_cycle(duty, c, slope=0.0, *, vin=4.0, load=8.0, l=35e-6, period=10e-6, roff=1e6, rd=0.0):
    """Off-state node elimination gives vsw=h*(vo+rd*iL), h=Roff/(Roff+rd)."""
    alpha = (1/load+1/roff)/c
    a1 = np.array([[0., 0.], [0., -alpha]])
    h = roff/(roff+rd)
    a2 = np.array([[-h*rd/l, -h/l], [h/c, -(1/load+1/(roff+rd))/c]])
    b = np.array([vin/l, 0.])
    on, off = affine(a1, b, duty*period), affine(a2, b, (1-duty)*period)
    x, xs = close_pulse(on, off)
    direction = np.array([1., 0.])
    f1, f2 = a1 @ xs+b, a2 @ xs+b
    saltation = np.eye(2)+np.outer(f2-f1, direction)/(f1[0]+slope)
    jac = off[:-1, :-1] @ saltation @ on[:-1, :-1]
    return x, xs, jac, xs[0]+slope*duty*period


def buck_cycle(ton, toff, *, line, load, inductance, capacitance, esr):
    """With capacitor ESR r, vo=k*(vc+r*i); k=R/(R+r). Solve the two affine strokes."""
    k = load/(load+esr)
    output = np.array([k*esr, k])
    a = np.array([[-k*esr/inductance, -k/inductance],
                  [k/capacitance, -1/((load+esr)*capacitance)]])
    on = affine(a, np.array([line/inductance, 0]), ton)
    off = affine(a, np.zeros(2), toff)
    x, xs = close_pulse(on, off)
    return x, xs, output
