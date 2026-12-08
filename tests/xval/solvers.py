"""Sequential batch drivers. SIMPLIS parsing and process handling belong to the existing bridge."""
from dataclasses import dataclass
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


def ngspice(exe, folder, text, probes, *, step=None, end=None, start=0., level=0,active=False,
            method="gear", timeout=100.):
    folder.mkdir(parents=True,exist_ok=True)
    cp=columns(text,probes,"ngspice")
    rel=(1.6e-5 if active else 1e-8)/2**level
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


def simplis(exe, folder, text, probes, npt=2001, conv=1e-11, timeout=100.):
    text=re.sub(r"PSP_NPT=\d+",f"PSP_NPT={npt}",text)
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
