"""An independent four-state KCL reference for the centre-tapped finite-leakage bridge."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from .metrics import phase_mesh


def half_orbit(rtol):
    """Eliminate the output inductor current with i_o=-(i1+i2).
    Its magnetic energy adds Lo*[0,1,1]^T[0,1,1] to the winding matrix.
    Positive diode-pair current flows from a winding into the output."""
    T=10e-6; Lo=47e-6; C=8e-6; load=6.; r=.035; off=1e7; vf=.3
    L=np.array([[100,49.5,-49.5],[49.5,25,-24.6],[-49.5,-24.6,25.]])*1e-6
    L[1:,1:]+=Lo
    inv=np.linalg.inv(L); bus=24*(1e7-.04)/(1e7+.04)
    rp=.22+2*(.04*1e7)/(.04+1e7)
    swap=np.array([[-1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1.]])
    def diode(curr):
        return np.minimum(off*curr,vf+r*curr)
    def arcs(initial):
        pieces=[]; state=initial
        for a,b,supply in ((0,.32*T,bus),(.32*T,.5*T,0.)):
            def field(t,x):
                ip,i1,i2,v=x
                sec=v+diode(-x[1:3])-.09*x[1:3]
                return np.r_[inv@np.r_[supply-rp*ip,sec],(-i1-i2-v/load)/C]
            def jac(t,x):
                slopes=np.where(-x[1:3]>=vf/(off-r),r,off)
                j=np.zeros((4,4))
                j[:3,:3]=inv@np.diag(np.r_[-rp,-.09-slopes])
                j[:3,3]=inv@np.array([0,1,1])
                j[3]=[0,-1/C,-1/C,-1/(load*C)]
                return j
            s=solve_ivp(field,(a,b),state,method="Radau",dense_output=True,jac=jac,
                        rtol=rtol,atol=rtol*1e-2)
            if not s.success:raise ArithmeticError(s.message)
            pieces.append(s); state=s.y[:,-1]
        return pieces
    def residual(x):
        return swap@arcs(x)[-1].y[:,-1]-x
    x=root(residual,[-.5,0.,-1.,7.],tol=1e-9).x
    if np.max(abs(residual(x)))>1e-7:raise ArithmeticError("independent half-period closure failed")
    pieces=arcs(x)
    def at(times):
        phase=times%T
        u=phase%(.5*T)
        mask=u<.32*T
        data=np.empty((4,len(u)))
        for ids,s in [(mask,pieces[0]),(~mask,pieces[1])]:
            if ids.any(): data[:,ids]=s.sol(u[ids])
        second=phase>=.5*T
        data[:,second]=swap@data[:,second]
        ip,i1,i2,v=data
        return {"Lp.i":ip,"Ls1.i":i1,"Ls2.i":i2,"Lo.i":-i1-i2,"load.v":v,"Co.v":v,
                "D1.i":-i1,"D2.i":-i2,"D1.v":diode(-i1),"D2.v":diode(-i2)}
    base=np.unique(np.r_[np.linspace(0,.5*T,513),*[s.t for s in pieces]])
    t=np.unique(np.r_[base,base+.5*T])
    out={}
    for name,v in at(phase_mesh(T)).items():out[name,"wave"]=v
    for name,v in at(t).items():
        out[name,"min"]=min(v);out[name,"max"]=max(v);out[name,"end"]=v[-1]
    nodes,weights=np.polynomial.legendre.leggauss(8)
    steps=np.diff(t)
    times=(t[:-1,None]+steps[:,None]*(1+nodes)/2).ravel()
    weights=(steps[:,None]*weights/(2*T)).ravel()
    for name,v in at(times).items():
        out[name,"avg"]=float(weights@v)
        out[name,"rms"]=float(np.sqrt(weights@(v*v)))
    return out
