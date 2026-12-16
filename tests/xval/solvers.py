"""Sequential batch drivers. SIMPLIS parsing and process handling belong to the existing bridge."""
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from pwlx import simplis_bridge as B

from .probes import columns


@dataclass
class Table:
    t: np.ndarray
    y: dict
    detail: str = ""


def _ngraw(path):
    """Read a single native binary raw plot. ngspice writes doubles in host byte order."""
    data=path.read_bytes()
    head,mark,body=data.partition(b"Binary:\n")
    if not mark:
        head,mark,body=data.partition(b"Binary:\r\n")
    ascii_plot=not mark
    if ascii_plot:
        head,mark,body=data.replace(b"\r\n",b"\n").partition(b"Values:\n")
        if not mark:
            raise ValueError("missing ngspice raw plot")
    words=head.decode("ascii","replace")
    names=re.findall(r"^\s*\d+\s+(\S+)\s+\S+.*$",words.split("Variables:")[-1],re.M)
    count=int(re.search(r"No. Points:\s*(\d+)",words)[1])
    dtype=np.complex128 if re.search(r"Flags:.*complex",words) else np.float64
    if ascii_plot:
        numbers=np.fromstring(body.replace(b",",b" "),sep=" ")
        width=2 if dtype==np.complex128 else 1
        data=numbers.reshape(count,1+width*len(names))[:,1:].copy()
        values=data.view(dtype).reshape(-1)
    else:
        values=np.frombuffer(body,dtype=dtype)
    if values.size!=count*len(names):
        raise ValueError("incomplete or multiple raw plots")
    return names,values.reshape(count,len(names))


def ngspice_reltol(level, active):
    """relative tolerance of the ngspice ladder at a level: 1.6e-5 for decks with switching elements, 1e-8 for linear
    ones, halved per level"""
    return (1.6e-5 if active else 1e-8)/2**level


def ngspice(exe, folder, text, probes, *, step=None, end=None, start=0., level=0,active=False,
            method="gear", timeout=100.):
    folder.mkdir(parents=True,exist_ok=True)
    cp=columns(text,probes,"ngspice")
    rel=ngspice_reltol(level,active)
    options=f".options method={method} maxord=2 trtol=50 itl4=400 reltol={rel:g} abstol={rel*1e-6:g} vntol={rel*.01:g} chgtol={rel*1e-9:g}"
    save=".save "+" ".join(f"v({n})" for _,n in cp)
    if step is not None:
        text=re.sub(r"(?im)^\.tran .*$",f".tran {step:.17g} {end:.17g} {start:.17g} {step:.17g} UIC",text)
    text=re.sub(r"(?im)^\.end\s*$",lambda _:options+"\n"+save+"\n.end\n",text)
    (folder/"deck.cir").write_text(text,encoding="ascii",errors="backslashreplace")
    with (folder/"solver.log").open("wb") as log:
        try:
            proc=subprocess.run([str(exe),"-n","-b","-r","deck.raw","deck.cir"],cwd=folder,
                                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=timeout,
                                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"ngspice exceeded the {timeout:g} s point timeout") from exc
    log=(folder/"solver.log").read_text(errors="replace")
    errors=[l.strip() for l in log.splitlines() if re.search(r"(?i)error[: ]|timestep too small|simulation.*aborted|fatal",l)]
    if proc.returncode or errors:
        raise ValueError("ngspice "+(" / ".join(errors[-3:]) or f"exit {proc.returncode}: {log[-350:]}"))
    names,vals=_ngraw(folder/"deck.raw")
    idx={n.lower():i for i,n in enumerate(names)}
    if not np.all(np.isfinite(vals)):
        raise ValueError("ngspice returned non-finite data")
    return Table(vals[:,0].real,{p.name:p.value(vals[:,idx[f"v({n.lower()})"]]) for p,n in cp},
                 "singular-matrix warning" if "singular matrix" in log.lower() else "")


def simplis(exe, folder, text, probes, npt=2001, conv=1e-11, timeout=100., window=None):
    """One SIMPLIS run; npt uniform output points (PSP_NPT) over the transient, or over window = (start, end)
    (PSP_START / PSP_END), plus SIMPLIS's own points on both sides of every switching instant."""
    psp=f"PSP_NPT={npt}"+(f" PSP_START={window[0]:.17g} PSP_END={window[1]:.17g}" if window else "")
    text=re.sub(r"PSP_NPT=\d+",psp,text)
    text=re.sub(r"(?m)^(\.POP .*)$",lambda m:m[1]+f"\n+ CONVERGENCE={conv:.1e}" if "CONVERGENCE=" not in m[1] else m[1],text)
    cp=columns(text,probes,"simplis")
    num={("#"+sp[1]).lower():sp[2] for line in text.splitlines() if (sp:=line.split()) and sp[0]==".NODE_MAP"}
    select=list(dict.fromkeys(f"V({num.get(n.lower(),n)})" for _,n in cp))
    text=text.replace(".PRINT ALL",".PRINT "+" \n+ ".join(" ".join(select[i:i+8]) for i in range(0,len(select),8)))
    run=B.run(text,str(folder),timeout=timeout,exe=str(exe),raise_on_error=False)
    if not run.ok:
        error=" / ".join(str(m["id"])+" "+" ".join(m["text"].split())[:350] for m in run.errors)
        raise ValueError("SIMPLIS "+(f"{timeout:g} s timeout" if run.timed_out else error or f"exit {run.returncode}, POP {run.dbg['pop_ok']}"))
    ac="f2" in run.tables
    tab=run.tables["f2" if ac else "t2"]
    idx={n.lower():i for i,n in enumerate(tab["names"])}
    y={}
    for p,n in cp:
        key=f"v({n})".lower()
        if key+(".real" if ac else "") not in idx:
            key=f"v({num.get(n.lower(),n)})".lower()
        values=(tab["data"][:,idx[key+".real"]]+1j*tab["data"][:,idx[key+".imag"]]
                if ac else tab["data"][:,idx[key]])
        y[p.name]=p.value(values)
    return Table(tab["data"][:,0],y,run.banner or "")



def merge(tables):
    """one table of all samples in time order (the two sides of a switching instant keep their order); a row equal
    in time and values to the one before it (the same instant printed by two runs of one solution) is dropped"""
    t=np.concatenate([tab.t for tab in tables])
    order=np.argsort(t,kind="stable")
    t=t[order]
    y={n:np.concatenate([tab.y[n] for tab in tables])[order] for n in tables[0].y}
    same=np.diff(t)==0.
    for v in y.values():
        same&=np.diff(v)==0.
    keep=np.r_[True,~same]
    return Table(t[keep],{n:v[keep] for n,v in y.items()},tables[0].detail)


def switching_instants(table,npt):
    """SIMPLIS's switching instants in a transient table of npt uniform points: it prints both sides of every
    instant (left value first), so an instant is a row off the uniform grid or the first of two rows closer than
    1e-9 of the step; one time (the left side) per instant"""
    t=table.t
    h=(t[-1]-t[0])/(npt-1)
    off=(t-t[0])/h
    marked=(np.abs(off-np.round(off))>1e-6)|np.r_[np.diff(t)<1e-9*h,False]
    out=[]
    for x in t[marked]:
        if not out or x-out[-1]>1e-9*h:
            out.append(x)
    return np.array(out)


PRINT=1e-6       # SIMPLIS prints 7 significant digits: a located extremum stops refining at this fraction of scale
ZOOM_NPT=201     # output points of one zoom window: each zoom shrinks the spacing by (ZOOM_NPT - 1) / 2 = 100


def locate_extrema(exe,folder,text,probes,table,npt,start,end,scales,timeout=100.):
    """{(signal, 'max' / 'min'): value} of the extrema a uniform SIMPLIS transient table only samples: SIMPLIS evaluates
    its piecewise-linear solution at any requested instant (output window PSP_START / PSP_END), so an extremum that is
    not on a switching instant (there SIMPLIS prints both sides: the sample is the value) is located by zooming: a run
    whose output points cover the two grid intervals around the extreme sample, then the two around the new extreme
    sample, until its neighbouring samples differ from it by no more than SIMPLIS's print resolution (PRINT x scale)
    or a zoom moves the extreme value by no more than that (the value is located to the printed digits).  An extreme
    sample at either end of the readout window is the end value itself, not a peak between samples.  The located
    value is the extreme of every sample seen (it can only move outwards from the grid sample)."""
    t=table.t
    instants=switching_instants(table,npt)
    step=(t[-1]-t[0])/max(npt-1,1)
    inside=np.where((t>=start)&(t<=end))[0]
    out={}
    runs=0
    for n,v in table.y.items():
        for q,pick in (("max",np.argmax),("min",np.argmin)):
            sign=1. if q=="max" else -1.
            j=inside[pick(v[inside])]
            if j in (inside[0],inside[-1]) or len(instants) and np.min(np.abs(instants-t[j]))<=1e-9*step:
                continue
            best=float(v[j])
            a,b=t[max(j-1,inside[0])],t[min(j+1,inside[-1])]
            while b-a>8*np.finfo(float).eps*max(abs(a),abs(b),step):
                tab=simplis(exe,folder/f"zoom{runs}",text,probes,npt=ZOOM_NPT,window=(a,b),timeout=timeout)
                runs+=1
                w=tab.y[n]
                keep=np.where((tab.t>=a)&(tab.t<=b))[0]
                m=keep[pick(w[keep])]
                moved=abs(float(w[m])-best) if sign*(float(w[m])-best)>0 else 0.
                best=max(best,float(w[m]),key=lambda x:sign*x)
                near=[abs(w[i]-w[m]) for i in (m-1,m+1) if keep[0]<=i<=keep[-1] and tab.t[i]!=tab.t[m]]
                if max(near,default=0.)<=PRINT*scales[n] or moved<=PRINT*scales[n]:
                    break
                a,b=tab.t[max(m-1,keep[0])],tab.t[min(m+1,keep[-1])]
            out[n,q]=best
    return out


FASTER=(1.-math.exp(-1.))/2.    # middle sample off its chord by this fraction of the triple's variation: for
                                 # y = exp(-t / tau) sampled at spacing h the fraction is (1 - exp(-h / tau)) / 2,
                                 # so above it tau < h


def unresolved(table,npt):
    """signals with a transient faster than the output step after a SIMPLIS switching instant: on the samples
    after an instant up to two grid steps (or the next instant), a middle sample is off the chord of its two
    neighbours by more than FASTER of their variation (time constant below the step); the trapezoid of such
    samples is not the waveform's integral, nor are they its extrema.  A stretch with fewer than three samples (an
    instant closely followed by the next) is judged on the stretch after the last instant of its group."""
    t=table.t
    h=(t[-1]-t[0])/(npt-1)
    instants=switching_instants(table,npt)
    out=set()
    for t0,nxt in zip(instants,np.r_[instants[1:],t[-1]]):
        ids=np.where((t>t0)&(t<min(t0+2*h,nxt)))[0]
        if len(ids)<3:
            continue
        a,m,b=t[ids[:-2]],t[ids[1:-1]],t[ids[2:]]
        for n,v in table.y.items():
            if n in out:
                continue
            w0,w1,w2=v[ids[:-2]],v[ids[1:-1]],v[ids[2:]]
            chord=w0+(w2-w0)*(m-a)/(b-a)
            var=np.maximum(np.abs(w1-w0),np.abs(w2-w1))
            if np.any((np.abs(w1-chord)>FASTER*var)&(var>1e-6*float(np.max(np.abs(v)) or 1.))):
                out.add(n)
    return out
