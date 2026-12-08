"""Public-API observations and comparison against the standalone circuit oracle."""
import warnings

import numpy as np

from .circuits import public_circuit
from .reference import EPS, Reference, ReferenceError


def engine_measure(p,spec,ref,ts):
    sim = public_circuit(p,spec)
    t = spec["period"]
    try:
        tr = sim.transient(t,nsamp=len(ts))
    except Exception as e:
        e.add_note("transient")
        raise
    sampled = [tr.samples(n) for n in ref.observables]
    if any(len(times) != len(ts) or np.max(abs(times/t-ts)) > 8*EPS for times,y in sampled):
        raise ValueError("engine sampled at different times")
    names = ref.observables
    state = tr.state("end")
    out = dict(samples=np.column_stack([v for _,v in sampled]),
               final=np.array([state[n] for n in ref.states]),
               integral=np.array([tr.integral(n) for n in names]),
               integral_sq=np.array([tr.integral_sq(n) for n in names]),
               energy=np.array([tr.energy(e["name"]) for e in ref.branches]),
               event_times=np.array([e["t"]/t for e in tr.events]),
               sequence=[(e["kind"], tuple(sorted(map(tuple,e["changes"]))),
                          tuple(sorted(map(tuple,e["triggered"])))) for e in tr.events])
    try:
        periodic = sim.steady_state(record=True,nsamp=len(ts),tol=2e-13,n_init=2,max_iter=80,max_transient=150)
    except Exception as e:
        e.add_note("steady_state")
        raise
    out["steady"] = np.array([periodic.x0[sim.state_names.index(n)] for n in ref.states])
    out["steady_samples"] = np.column_stack([periodic.samples(n)[1] for n in names])
    out["steady_energy"] = np.array([periodic.energy(e["name"]) for e in ref.branches])
    # Zero is the chosen shooting boundary. Compare the events strictly inside the period.
    interior=[e for e in periodic.events if 0.<e["t"]<t]
    out["steady_event_times"] = np.array([e["t"]/t for e in interior])
    out["steady_sequence"] = [(e["kind"],tuple(sorted(map(tuple,e["changes"]))),
                               tuple(sorted(map(tuple,e["triggered"])))) for e in interior]
    return out,periodic.info


def normalized(a,b,floor):
    scale = np.maximum(floor,np.max(np.abs(b),axis=0) if b.ndim==2 else np.abs(b))
    return abs(a-b)/scale


def location(key,index,ref):
    if key.startswith("steady_"):
        key=key.removeprefix("steady_")
    if key in ("samples","integral","integral_sq"):
        return ref.observables[index[-1]]
    if key in ("final","steady"):
        return ref.states[index[-1]]
    if key == "energy":
        return ref.branches[index[-1]]["name"]
    return "event"


def refined_record(ref,x,ts,key=None,base=0):
    high = ref.measurements(ref.period(x,level=base,initial_key=key),ts,base)
    for level in range(base+1,5):
        low = high
        high = ref.measurements(ref.period(x,level=level,initial_key=key),ts,level)
        if low["sequence"] != high["sequence"]:
            continue
        deltas = {k: normalized(low[k], v, ref.t if k in ("integral","integral_sq","energy") else 1.)
                  for k,v in high.items() if k != "sequence"}
        if all(np.max(d,initial=0.) <= 1e-11 for d in deltas.values()):
            return low,high,level
    raise ReferenceError("event/trajectory/quadrature refinement did not agree to 1e-11")


def compare(p,spec,confirm_attraction=False):
    ref = Reference(spec)
    ts = np.arange(19)/19.
    low,high,level=refined_record(ref,ref.initial,ts)
    ss,it,ss_key,ss_level = ref.settle()
    if confirm_attraction:
        perturb=.001*np.maximum(1.,abs(ref.initial))/np.arange(1,len(ref.initial)+1)
        second,_,_,_=ref.settle(ref.initial+perturb)
        if max(abs(ss-second))>1e-11:
            raise ReferenceError("secondary start settles to a different orbit")
    high["steady"] = ss
    steady_low,steady_high,steady_verified=refined_record(ref,ss,ts,ss_key,ss_level)
    for data,values in ((low,steady_low),(high,steady_high)):
        for key in ("samples","energy","event_times","sequence"):
            data["steady_"+key]=values[key]
        if data is low:
            data["steady"]=values["final"]
    if np.max(abs(steady_high["final"]-ss))>1e-11:
        raise ReferenceError("settled state fails refined closure")
    # A backward-error allowance for the small dense tableaux and modal bases.
    # Each reported field also carries its own half-step/quadrature discrepancy.
    condition = max(m.condition for m in ref.modes.values())
    rounding = 48*EPS*max(1.,condition)
    result = dict(seed=spec["seed"],mix=spec["mix"],status="pass",events=len(high["sequence"]),
                  settle_periods=it,condition=condition,ref_delta=0.,worst=0.,ratio=0.,field="",
                  state_events=sum(e[0]=="state" for e in high["sequence"]),
                  refinements=level, steady_refinements=steady_verified,reference_rounding=rounding)
    limits = {}
    for key,actual in high.items():
        if key.endswith("sequence"):
            continue
        floor = spec["period"] if key in ("integral","integral_sq","energy","steady_energy") else 1.
        diff = normalized(low[key],actual,floor)
        result["ref_delta"] = max(result["ref_delta"],float(np.max(diff,initial=0.)))
        limits[key] = np.maximum(rounding,4*diff)
    if result["ref_delta"] > 1e-11:
        raise ReferenceError("refinement disagreement %.4g"%result["ref_delta"])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",UserWarning)
            candidate,info = engine_measure(p,spec,ref,ts)
    except Exception as exc:
        orbit=ref.period(ref.initial,level=1)
        result.update(status="engine_error",field=type(exc).__name__,detail=str(exc),
                      api=getattr(exc,"__notes__",["observation"])[-1],
                      reference=dict(state_names=ref.states,initial=ref.initial.tolist(),steady_state=ss.tolist(),
                                     transient_final=orbit.final.tolist(),
                                     events=[dict(t=t*spec["period"],kind=kind,changes=changes,
                                                  state=next((z[:-1].tolist() for left,_,z,_ in orbit.pieces
                                                              if abs(left-t)<1e-13),[]))
                                             for t,kind,changes,_ in orbit.events]))
        result.pop("worst")
        result.pop("ratio")
        return result
    result["newton_iterations"] = info["iterations"]
    for field in ("sequence","steady_sequence"):
        if candidate[field] != high[field]:
            result.update(status="sequence",field=field,detail={"reference":high[field],"engine":candidate[field]})
            result.pop("worst")
            result.pop("ratio")
            return result
    for key,a in candidate.items():
        if key.endswith("sequence") or not a.size:
            continue
        b = high[key]
        if not np.isfinite(a).all():
            result.update(status="nonfinite",field=key)
            return result
        floor = spec["period"] if key in ("integral","integral_sq","energy","steady_energy") else 1.
        delta = normalized(a,b,floor)
        ratio = delta/limits[key]
        idx = np.unravel_index(np.argmax(ratio),ratio.shape)
        result["worst"] = max(result["worst"],float(np.max(delta)))
        if ratio[idx] > result["ratio"]:
            result.update(ratio=float(ratio[idx]),field=key+"/"+location(key,idx,ref),
                          detail=dict(index=list(map(int,idx)),engine=float(a[idx]),reference=float(b[idx]),
                                      abs_error=float(abs(a[idx]-b[idx])),normalized_error=float(delta[idx]),
                                      estimated_error=float(limits[key][idx])))
    if result["ratio"] > 1.:
        result["status"] = "numeric"
    return result
