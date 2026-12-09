"""Nonloading voltage readouts shared by the two foreign deck writers."""
from dataclasses import dataclass, replace
import json
import re

import numpy as np

from pwlx.netlist.deck import Device


@dataclass(frozen=True)
class Probe:
    name: str
    channel: str
    gain: float = 1.
    curve: tuple = ()

    def value(self, y):
        y = self.gain * y
        if not self.curve:
            return y
        v, q = np.asarray(self.curve).reshape(-1,2).T
        j = np.clip(np.searchsorted(v,y)-1,0,len(v)-2)
        return q[j]+(y-v[j])*(q[j+1]-q[j])/(v[j+1]-v[j])


def readouts(deck, names):
    """Insert a 0 V current sensor only for the requested current channels."""
    ds = list(deck.elements)
    devices = {d.name:d for d in ds}
    used = {n.lower() for d in ds for n in (d.name,*d.nodes)}
    def fresh(stem):
        n = stem
        while n.lower() in used:
            n += "x"
        used.add(n.lower())
        return n
    extra, probes = [], []
    for j,name in enumerate(dict.fromkeys(names)):
        node = fresh(f"xvout{j}")
        witness = fresh(f"Exv{j}")
        curve=()
        if name.startswith("v(") and name.endswith(")"):
            pins = (name[2:-1],"0")
        else:
            element,what=name.rsplit(".",1)
            d=devices[element]
            if what=="q" and d.kind=="d":
                probes.append(Probe(name,"charge:"+element))
                continue
            if what=="i":
                mid=fresh(f"xvmid{j}")
                sensor=fresh(f"Vxv{j}")
                index=next(k for k,v in enumerate(ds) if v.name==element)
                ds[index]=replace(ds[index],nodes=(mid,*ds[index].nodes[1:]))
                extra.append(Device(d.pos,"v",sensor,(d.nodes[0],mid),(0.,),form="dc"))
                extra.append(Device(d.pos,"h",fresh(f"Hxv{j}"),(node,"0"),(1.,),(sensor,)))
                probes.append(Probe(name,node))
                continue
            pins=d.nodes[:2]
            if what=="q":
                curve=d.values
        extra.append(Device(deck.pos,"e",witness,(node,"0",*pins),(1.,)))
        probes.append(Probe(name,node,curve=curve))
    return replace(deck,elements=tuple(ds+extra)),probes


def integrators(deck, probes, span):
    """The exact average of each linear readout over [0, span] as the end value of an integrator on its ideal
    witness node (the circuit does not see it): a unit transconductance into a capacitor C = span, v = integral /
    span.  A piecewise-linear simulator solves it exactly (a linear state of the network).  A charge readout through
    a curve (CQ) or a recovery-charge readout gets none.  Returns (deck, probes, {readout: probe of its average})."""
    used = {n.lower() for d in deck.elements for n in (d.name, *d.nodes)}

    def fresh(stem):
        n = stem
        while n.lower() in used:
            n += "x"
        used.add(n.lower())
        return n
    extra, added, read = [], [], {}
    for j, p in enumerate(probes):
        if p.channel.startswith("charge:") or p.curve:
            continue
        node = fresh(f"xvavg{j}")
        extra += [Device(deck.pos, "g", fresh(f"Gxvavg{j}"), ("0", node, p.channel, "0"), (1.,)),
                  Device(deck.pos, "c", fresh(f"Cxvavg{j}"), (node, "0"), (span,), params=(("ic", 0.),))]
        added.append(Probe(p.name + "#avg", node, p.gain))
        read[p.name] = p.name + "#avg"
    return replace(deck, elements=(*deck.elements, *extra)), [*probes, *added], read


def columns(text, probes, target):
    """Map witnesses to printed node columns. SIMPLIS may use aliases or node numbers."""
    aliases={}
    for line in text.splitlines():
        parts=line.split()
        if parts and parts[0].upper()==".NODE_MAP":
            aliases[parts[2]]="#"+parts[1]
    recovery={json.loads(a):(n,float(g)) for a,n,g in
              re.findall(r'^\* recovery (".*") = (\S+) (\S+)$',text,re.M)}
    result=[]
    for p in probes:
        if p.channel.startswith("charge:"):
            node,gain=recovery[p.channel[7:]]
            label=aliases.get(node,node) if target=="simplis" else node
            p=replace(p,gain=gain)
        elif target=="simplis":
            # Read the emitted witness branch by its node alias. Native and extra nodes
            # use different prefixes, and user names can collide with sanitized aliases.
            mapping = re.search(r'^\* node "'+re.escape(p.channel)+r'" = (\d+)$',text,re.M)
            if mapping:
                label=aliases.get(mapping[1],mapping[1])
            else:
                label="#n_"+p.channel
        else:
            label=p.channel
        result.append((p,label))
    return result
