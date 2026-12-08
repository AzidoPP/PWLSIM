"""Independent reduced-order period maps and Gaussian quadrature for the two worked converters."""
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from .checks import close, run
from pwlx.netlist import elaborate, load, simulate

CORPUS = Path(__file__).resolve().parent/"corpus"


def orbit(modes):
    """For dx/dt=A x+b, append 1, then M=prod exp([A,b;0,0] dt).
    Solve (I-Mxx)x0=Mx1. This reference stamps scalar KCL/KVL equations only.
    """
    order = len(modes[0][1])
    pieces = []
    product = np.eye(order+1)
    t = 0.
    for dt,A,b in modes:
        M = np.zeros((order+1,order+1))
        M[:order,:order], M[:order,-1] = A,b
        transition = expm(M*dt)
        pieces.append((t,t+dt,M,product.copy()))
        product = transition @ product
        t += dt
    x = np.linalg.solve(np.eye(order)-product[:-1,:-1],product[:-1,-1])
    z = np.r_[x,1.]
    def state(time):
        for start,stop,M,L in pieces:
            if time <= stop:
                return (expm(M*(time-start)) @ L @ z)[:-1]
        raise AssertionError(time)
    return state


def quadrature(fn, intervals):
    nodes,weights = np.polynomial.legendre.leggauss(16)
    return sum(h/2*sum(w*fn(t+h*(u+1)/2) for u,w in zip(nodes,weights)) for t,h in intervals)


def buck_period_map():
    """Two driven RL-C intervals share A. Series loss is Ron*i² and load loss is Vo²/R."""
    L,C,R,ron,T = 100e-6,10e-6,4.,.125,20e-6
    A = np.array([[-ron/L,-1/L],[1/C,-1/(R*C)]])
    worst = 0.
    doc = load(CORPUS/"stepped_buck.cir")
    for duty in (.19,.375,.87):
        high = T*duty
        state = orbit([(high,A,[12/L,0]),(T-high,A,[0,0])])
        d = elaborate(doc,{"duty":duty})
        result = simulate(d,nsamp=29)
        t, i = result.samples("l1.i")
        vt = result.samples("c1.v")[1]
        current,voltage = np.array([state(s) for s in t]).T
        intervals = [(0.,high),(high,T-high)]
        pout = quadrature(lambda s: state(s)[1]**2/R,intervals)/T
        psource = quadrature(lambda s: 12*state(s)[0],[(0.,high)])/T
        worst = max(worst,close(i,current),close(vt,voltage),close(result.power("rload"),pout),
                    close(-result.power("vin"),psource),close(result.x0,state(0.)),close(result.x1,state(T)))
    return worst


def resonant_period_map():
    """ip=C*dvc/dt and L*di/dt=[Vth-Rth*ip-vc, -Rload*is].
    The load current is -is. Both switch intervals have the same Thevenin resistance."""
    L = np.array([[1e-4,25e-6],[25e-6,25e-6]])
    C,R,ron,roff,T = 4e-6,4.,.125,1e6,20e-6
    rth = ron*roff/(ron+roff)
    A = np.zeros((3,3))
    A[0,1] = 1/C
    A[1:,:] = np.linalg.solve(L,[[-1,-rth,0],[0,0,-R]])
    modes=[]
    for lower in (roff,ron):
        vth = 12*lower/(roff+ron)
        b = np.r_[0., np.linalg.solve(L,[vth,0.])]
        modes.append((T/2,A,b))
    state = orbit(modes)
    result = simulate(elaborate(load(CORPUS/"resonant_halfbridge.cir")),nsamp=31)
    t, i = result.samples("rload.i")
    ref = np.array([state(s) for s in t])
    intervals = [(0.,T/2),(T/2,T/2)]
    rms = np.sqrt(quadrature(lambda s: state(s)[2]**2,intervals)/T)
    return max(close(i,-ref[:,2]),close(result.samples("cseries.v")[1],ref[:,0]),
               close(result.samples("lprimary.i")[1],ref[:,1]),close(result.rms("rload.i"),rms),
               close(result.power("rload"),rms*rms*R))


TESTS = [buck_period_map,resonant_period_map]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
