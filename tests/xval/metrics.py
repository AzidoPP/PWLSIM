"""Matched-time, window, state and ordered transition measurements."""
from dataclasses import dataclass
import math

import numpy as np
from pwlx import simplis_bridge as B


# Case-specific derived quantities (closed-form observables that are not plain window metrics),
# keyed by deck title: {title: (from_window(t, y, span) -> (values, scales), from_engine(result) -> (values, scales))}.
DERIVED={}


@dataclass
class Metrics:
    values: dict
    scales: dict
    events: list
    event_bar: float=0.
    refinement: dict=None


def read_names(d, main):
    names=[main]
    if d.analysis.kind!="ac":
        for e in d.elements:
            if e.kind in ("l","c","cq"):
                names.append(e.name+{"l":".i","c":".v","cq":".q"}[e.kind])
            if e.kind=="d" and "tau" in dict(e.params):
                names.append(e.name+".q")
            if e.kind in ("s","w","d"):
                names.extend((e.name+".i",e.name+".v"))
            if e.form=="pulse":
                names.append(e.name+(".v" if e.kind=="v" else ".i"))
    return list(dict.fromkeys(names))


def phase_mesh(span, deck=None):
    """Uniform observation times. For a pulse train choose the centre of a gap
    between edge phases modulo the sample step. A discontinuity has two limits."""
    step = span / 257
    offset = .371
    if deck is not None:
        phases = []
        for e in deck.elements:
            if e.form != "pulse":
                continue
            _, _, delay, rise, fall, width, period = e.values
            if period <= 0 or period >= span:
                continue
            starts = np.arange(delay, span, period)
            for edge in (0., rise, rise + width, rise + width + fall):
                instants = starts + edge
                phases.extend((instants[instants < span] / step) % 1.)
        if phases:
            phases.sort()
            gaps = np.diff([*phases, phases[0] + 1.])
            j = np.argmax(gaps)
            offset = (phases[j] + gaps[j] / 2) % 1.
    return (np.arange(257)+offset)/257*span


def positions(x):
    return np.where(x[1:]!=x[:-1])[0]+1


def threshold_events(deck,t,y):
    events=[]
    for e in deck.elements:
        if e.kind=="cq" and e.name+".q" in y:
            pairs=[(y[e.name+".q"],q,f"{e.name}:k{j}") for j,q in enumerate(e.values[3:-2:2],1)]
        elif e.form=="pulse" and e.name+(".v" if e.kind=="v" else ".i") in y:
            pairs=[(y[e.name+(".v" if e.kind=="v" else ".i")],sum(e.values[:2])/2,e.name)]
        elif deck.title=="saturating winding" and e.kind=="l":
            pairs=[(y[e.name+".i"],1.,e.name+":k1")]
        else:continue
        for signal,level,label in pairs:
            f=np.asarray(signal)-level
            ids=np.flatnonzero(abs(f)>max(abs(f),default=0.)*1e-7)
            for j in positions(f[ids]>0):
                a,b=ids[j-1:j+1]
                # An observed equality at a slope discontinuity is already the
                # crossing. Interpolation across it biases time toward the steeper side.
                when=t[a+1] if b>a+1 else t[a]+(t[b]-t[a])*(-f[a])/(f[b]-f[a])
                events.append((float(when),label+("+" if f[b]>0 else "-")))
    return events


def transitions(deck,t,y):
    """Infer observable conduction-state changes; unresolved zero-power branches have no label."""
    events=threshold_events(deck,t,y)
    for e in deck.elements:
        if e.kind not in ("s","w","d"):
            continue
        if e.name+".v" not in y or e.name+".i" not in y:
            continue
        v=np.asarray(y[e.name+".v"])
        i=np.asarray(y[e.name+".i"])
        p=dict(e.params)
        on=p["ron"]; off=p["roff"]; vf=p.get("vf",0.)
        if on==off:
            continue
        # Compare distances to constitutive lines in normalized voltage/current coordinates.
        vs=max(np.max(abs(v)),abs(vf),1e-14)
        amps=max(np.max(abs(i)),1e-14)
        if e.kind=="d" and "tau" not in p and vf>0 and on<off<math.inf:
            # The two slopes meet at (v*, i*). A microampere pulse at the
            # knee is observable regardless of the peak current elsewhere.
            knee=vf/(1-on/off)
            vs=np.maximum(abs(v), knee)
            amps=np.maximum(abs(i), knee/off)
        def distance(r,shift):
            if math.isinf(r):
                return abs(i)/amps
            return abs((v-shift)-r*i)/np.hypot(vs,r*amps)
        d_on,d_off=distance(on,vf),distance(off,0.)
        keep=(np.maximum(d_on,d_off)>1e-6)&(np.minimum(d_on,d_off)<.25*np.maximum(d_on,d_off))
        ids=np.flatnonzero(keep)
        if len(ids)<2:
            continue
        active=d_on[ids]<d_off[ids]
        for j in positions(active):
            when=(t[ids[j-1]]+t[ids[j]])/2
            events.append((when,e.name+"="+str(int(active[j]))))
    return sorted(events)


def window(tab,a,b):
    """Clip to a closed window, preserving repeated timestamps and excluding the next cycle."""
    t=tab.t
    tol=max(1e-12*(b-a),8*math.ulp(max(abs(a),abs(b))))
    if t[0]>a+max(tol,.002*(b-a)) or t[-1]<b-tol:
        raise ValueError(f"incomplete recording [{t[0]:.9g},{t[-1]:.9g}], need [{a:.9g},{b:.9g}]")
    inside=(t>a+tol)&(t<b-tol)
    ti=np.r_[a,t[inside],b]-a
    y={}
    for n,v in tab.y.items():
        left=np.interp(a+tol,t,v)
        if a<t[0] and len(t)>1 and t[1]>t[0]:
            left=v[0]-(t[0]-a)*(v[1]-v[0])/(t[1]-t[0])
        right=np.interp(b-tol,t,v)
        if np.any(inside):
            # Exact duplicate event rows can include a next-cycle change at the terminal instant.
            j=np.searchsorted(t,b-tol,side="left")
            if j<len(t)-1 and t[j+1]-t[j]<=tol:
                right=v[j]
        y[n]=np.r_[left,v[inside],right]
    return ti,y


def phasors(values):
    return Metrics({(n,"phasor"):v for n,v in values.items()},
                   {n:float(np.max(np.abs(v))) for n,v in values.items()},[])


def from_table(deck,tab,names,span,start=0.,observation_deck=None):
    if deck.analysis.kind=="ac":
        from pwlx.netlist.grids import grid
        a=deck.analysis; fs=np.array(grid(a.mode,a.values,a.pos))
        j=np.array([np.argmin(abs(tab.t-f)) for f in fs])
        if np.max(abs(tab.t[j]/fs-1))>1e-6:
            raise ValueError(f"frequency mismatch {tab.t[j]} vs {fs}")
        return phasors({n:tab.y[n][j] for n in names})
    t,y=window(tab,start,start+span)
    vals={}; scales={}
    phases=phase_mesh(span,observation_deck or deck)
    for n,v in y.items():
        lo,hi=v[:-1],v[1:]
        dt=np.diff(t)/span
        vals[n,"wave"]=np.interp(phases,t,v)
        vals[n,"avg"]=float(dt@((lo+hi)/2))
        vals[n,"rms"]=float(np.sqrt(max(0.,dt@((lo*lo+lo*hi+hi*hi)/3))))
        vals[n,"max"]=float(max(v)); vals[n,"min"]=float(min(v))
        vals[n,"end"]=float(v[-1])
        scales[n]=float(max(abs(v)))
    if deck.title in DERIVED:
        extra,extra_scales=DERIVED[deck.title][0](t,y,span)
        vals.update(extra); scales.update(extra_scales)
    return Metrics(vals,scales,transitions(deck,t,y))


def engine_metrics(deck,r,names,span,readouts=None):
    if deck.analysis.kind=="ac":
        return phasors({n:r.value(n) for n in names})
    times=phase_mesh(span,deck)
    vals={};scales={}; signals={}
    parts=getattr(r,"parts",(r,))
    for n in names:
        expr=(readouts or {}).get(n,n)
        wave=np.full(len(times), np.nan)
        for part in parts:
            ids=(times>=part.t0)&(times<part.t1)
            if ids.any():
                wave[ids]=B.pwl_eval(part,expr,times[ids])
        vals[n,"wave"]=wave
        vals[n,"avg"]=r.avg(expr); vals[n,"rms"]=r.rms(expr)
        peak=r.peak(expr); vals[n,"max"]=peak["max"]; vals[n,"min"]=peak["min"]
        vals[n,"end"]=r.value(expr,"end")
        t,signals[n]=r.wave(expr); scales[n]=float(max(abs(signals[n])))
    previous={}; actual=[]
    observable={e.name for e in deck.elements if e.kind in ("s","w","d") and
                e.name+".i" in names and e.name+".v" in names}
    for part in parts:
        for piece in part.pieces:
            config=dict(zip(part.sw_names,part.piece_configuration(piece).key))
            for n in sorted(observable.intersection(config,previous)):
                if config[n]!=previous[n]:
                    actual.append((piece.ta,n+"="+str(config[n])))
            previous=config
    actual.extend(threshold_events(deck,t,signals))
    if deck.title in DERIVED:
        extra,extra_scales=DERIVED[deck.title][1](r)
        vals.update(extra); scales.update(extra_scales)
    return Metrics(vals,scales,sorted(actual))


def delta(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))


def event_comparison(a,b,span,resolution):
    """Pair like edges in occurrence order and check the order across labels.

    An inversion is indistinguishable only if both traces place the two
    events within one resolution interval. Every matched time is judged.
    """
    from collections import defaultdict, deque

    def interior(events):
        return [(t, (label,)) for t, label in events if resolution < t < span-resolution]

    x, y = interior(a), interior(b)
    by_label = defaultdict(deque)
    for t, label in y:
        by_label[label].append(t)
    matched = []
    latest = earlier = -math.inf
    j = 0
    if len(x) != len(y):
        return False, math.nan, str(x), str(y)
    for start, label in x:
        if not by_label[label]:
            return False, math.nan, str(x), str(y)
        end = by_label[label].popleft()
        while x[j][0] < start-resolution:
            earlier = max(earlier, matched[j][0])
            j += 1
        if end < earlier or end < latest-resolution:
            return False, math.nan, str(x), str(y)
        latest = max(latest, end)
        matched.append((end, label))
    error = max((abs(u[0]-v[0]) for u,v in zip(x,matched)),default=0.) / span
    return True, error, str(x), str(matched)


# ---------------------------------------------------------------------------------------------------------------
# Acceptance rule.
# One function for every three-way table: the xval corpus judge (crosscheck.py) and tests/elements/threeway.py.

PASS = ("IN", "NEAR")
# Verdicts: IN / NEAR (passed), OUT (failed), ROUTE-OUT (2 references, engine routes disagree: failed),
# NO-ROUTE (2 references, no second engine route: not passed), SINGLE (one usable reference tool: not passed),
# NOREF (no usable reference tool: not passed), ENGINE-ERROR (engine raised while a tool ran: failed).
FAILED = ("OUT", "ROUTE-OUT", "ENGINE-ERROR")


def _band(d_e, d_ref):
    return "IN" if d_e <= d_ref else "NEAR" if d_e <= 10. * d_ref else "OUT"


def three_way_verdict(engine, refs, closed_form=None, route=None, floor=0., closed_rel=1e-12, closed_bar=None):
    """Judge one real quantity (scalar, or an array judged pointwise: waveform / event times).

    engine       the engine value E (None if the engine failed)
    refs         {tool: (value, error_bar)} of the tools that ran; error_bar is the tool's measured bar
                 (absolute, same units); a non-finite bar or value makes the tool unusable
    closed_form  closed form c or None; it is a reference with bar closed_rel * |c|
    route        the engine's second route (precision='full' / second method) or None
    floor        print / round-off resolution of the coarsest reference (absolute); d_ref >= floor
    closed_rel   bar of the closed form relative to |c| (1e-12), or closed_bar (absolute) when given

    Returns a dict: verdict, band, centre, d_ref, d_E, n_refs, refs_used, flagged (tools outside 10x their
    bar from the closed form, left out of d_ref and of n_refs), route_dev, tag.
    """
    usable = {}
    for t, (v, e) in refs.items():
        if v is None or e is None:
            continue
        a = np.asarray(v, dtype=float)
        if a.size == 0 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(np.asarray(e, dtype=float))):
            continue
        usable[t] = (a, np.asarray(e, dtype=float))
    flagged = []
    if closed_form is not None:
        c = np.asarray(closed_form, dtype=float)
        e_c = closed_rel * np.abs(c) if closed_bar is None else np.broadcast_to(float(closed_bar), c.shape)
        for t, (a, e) in list(usable.items()):
            if np.any(np.abs(a - c) > 10. * np.maximum(e, e_c)):
                flagged.append(t)
                del usable[t]
        centre = c
        dists = [np.abs(a - c) + e for a, e in usable.values()] + [e_c]
    elif usable:
        stack = np.array([np.broadcast_to(a, np.broadcast_shapes(*(x.shape for x, _ in usable.values())))
                          for a, _ in usable.values()])
        centre = np.median(stack, axis=0)          # the mean for two references
        dists = [np.abs(a - centre) + e for a, e in usable.values()]
    else:
        centre = None
    out = dict(n_refs=len(usable), refs_used=",".join(sorted(usable)), flagged=",".join(flagged),
               centre=centre, d_ref=np.nan, d_E=np.nan, band="", route_dev=np.nan, tag=f"{len(usable)}-ref")
    if centre is None:
        out.update(verdict="NOREF" if engine is not None else "ENGINE-ERROR" if refs else "NOREF")
        return out
    scale_m = float(np.max(np.abs(centre))) if np.size(centre) else 0.
    d_ref = max(float(np.max(np.maximum.reduce([np.broadcast_to(d, np.shape(centre)) for d in dists]))),
                1e-12 * scale_m, float(floor))
    out["d_ref"] = d_ref
    if engine is None or not np.all(np.isfinite(engine)) or not np.size(engine):
        out.update(verdict="ENGINE-ERROR")
        return out
    d_e = float(np.max(np.abs(np.asarray(engine, dtype=float) - centre)))
    band = _band(d_e, d_ref)
    out.update(d_E=d_e, band=band)
    if route is not None:
        out["route_dev"] = float(np.max(np.abs(np.asarray(route, dtype=float) - np.asarray(engine, dtype=float))))
    if len(usable) == 0:
        out["verdict"] = "NOREF"
    elif len(usable) == 1:
        out["verdict"] = "SINGLE"
    elif len(usable) == 2 and band != "OUT":
        if route is None:
            out["verdict"] = "NO-ROUTE"
        elif not out["route_dev"] <= 10. * d_ref:
            out["verdict"] = "ROUTE-OUT"
        else:
            out["verdict"] = band
    else:
        out["verdict"] = band
    return out


def complex_parts(z):
    """(magnitude in dB, phase in degrees) of a complex value or array."""
    z = np.asarray(z, dtype=complex)
    return 20. * np.log10(np.maximum(np.abs(z), 1e-300)), np.angle(z, deg=True)


def complex_bars(z, e, fx=False):
    """Error bar of a complex reference with absolute bar e, in dB and degrees; SIMPLIS-FX: at least 0.5 dB and
    1 degree (SIMPLIS Reference Manual section 11.2)."""
    rel = np.asarray(e, dtype=float) / np.maximum(np.abs(np.asarray(z, dtype=complex)), 1e-300)
    e_db = 20. * np.log10(1. + rel)
    e_deg = np.degrees(np.minimum(rel, np.pi))
    if fx:
        e_db, e_deg = np.maximum(e_db, .5), np.maximum(e_deg, 1.)
    return e_db, e_deg


def three_way_complex(engine, refs, closed_form=None, route=None, fx_tools=()):
    """Magnitude (dB) and phase (deg) judged separately with three_way_verdict; returns (mag, phase, worse).
    Phases are unwrapped relative to the centre (the closed form, else the first reference)."""
    order = ("ENGINE-ERROR", "OUT", "ROUTE-OUT", "NO-ROUTE", "SINGLE", "NOREF", "NEAR", "IN")
    anchor = closed_form if closed_form is not None else next((v for v, _ in refs.values() if v is not None), None)
    if np.ndim(anchor):
        # At each frequency use that point's own magnitude, spread, and
        # refinement errors. An uncertain pass band cannot mask a stop-band miss.
        shape = np.shape(anchor)
        if not np.size(anchor):
            raise ValueError("empty phasor sweep")
        def point(value, index):
            return None if value is None else np.broadcast_to(value, shape)[index]
        points = []
        for index in np.ndindex(shape):
            here = {t: (point(v, index), point(e, index)) for t, (v, e) in refs.items()}
            points.append(three_way_complex(point(engine, index), here, point(closed_form, index),
                                            point(route, index), fx_tools))
        def worst(results):
            def rank(r):
                relative = r["d_E"]/r["d_ref"] if r["d_ref"] > 0. else 0.
                return order.index(r["verdict"]), -relative
            i = min(range(len(results)), key=lambda i: rank(results[i]))
            return dict(results[i], index=i)
        return tuple(worst(group) for group in zip(*points))
    def split(z):
        if z is None:
            return None, None
        mag, ph = complex_parts(z)
        if anchor is not None:
            ref_ph = complex_parts(anchor)[1]
            ph = ref_ph + (ph - ref_ph + 180.) % 360. - 180.
        return mag, ph
    rm, rp = {}, {}
    for t, (v, e) in refs.items():
        if v is None:
            continue
        mag, ph = split(v)
        # Relative to the known phasor when available. Dividing by a
        # measured zero would turn a tiny absolute error into an unlimited bar.
        scale = v if closed_form is None else np.where(np.abs(closed_form) > 0, closed_form, v)
        e_db, e_deg = complex_bars(scale, e, t in fx_tools)
        rm[t], rp[t] = (mag, e_db), (ph, e_deg)
    em, ep = split(engine)
    cm, cp = split(closed_form)
    qm, qp = split(route)
    # closed form bar 1e-12 relative: 8.7e-12 dB and 5.7e-11 degrees
    mag = three_way_verdict(em, rm, cm, qm, closed_bar=20. * np.log10(1. + 1e-12))
    pha = three_way_verdict(ep, rp, cp, qp, closed_bar=np.degrees(1e-12))
    worse = min((mag, pha), key=lambda r: order.index(r["verdict"]))
    return mag, pha, worse
