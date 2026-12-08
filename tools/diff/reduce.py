"""Preserve the same discrepancy while shrinking well-posed circuit records."""
import copy


def connected(spec):
    nodes = {}
    for e in spec["elements"]:
        if e["kind"] == "K":
            continue
        a,b = e["a"],e["b"]
        nodes.setdefault(a,set()).add(b)
        nodes.setdefault(b,set()).add(a)
    seen, frontier = {"0"}, ["0"]
    while frontier:
        for other in nodes.get(frontier.pop(),()):
            if other not in seen:
                seen.add(other)
                frontier.append(other)
    return bool(nodes) and seen == set(nodes)


def without(spec,names):
    spec = copy.deepcopy(spec)
    elements = [e for e in spec["elements"] if e["name"] not in names and
                (e["kind"] != "K" or not set(e["members"]) & names)]
    spec["elements"] = elements
    used = {e["gate"] for e in elements if e["kind"]=="SW"}
    spec["gates"] = {g:s for g,s in spec["gates"].items() if g in used}
    return spec


def reduce_case(spec, accepts):
    tries = 0
    def preserves(s):
        nonlocal tries
        if not connected(s):
            return False
        tries += 1
        return accepts(s)

    def prune(s):
        width = max(1,len(s["elements"])//2)
        while width:
            for first in range(0,len(s["elements"]),width):
                names = {e["name"] for e in s["elements"][first:first+width]}
                proposal = without(s,names)
                if preserves(proposal):
                    s = proposal
                    break
            else:
                width //= 2
        # A short-circuit removal contracts an edge and relabels the terminals that remain.
        for e in s["elements"]:
            if e["kind"]=="K" or e["a"]==e["b"]:
                continue
            proposal=without(s,{e["name"]})
            keep,drop=sorted((e["a"],e["b"]),key=lambda v:(v!="0",v))
            for other in proposal["elements"]:
                for term in ("a","b"):
                    if other.get(term)==drop:
                        other[term]=keep
            if preserves(proposal):
                return prune(proposal)
        return s

    spec = prune(copy.deepcopy(spec))
    for t in (1.,.5,.125):
        if spec["period"]==t:
            break
        proposal=dict(spec,period=t)
        if preserves(proposal):
            spec=proposal
            break
    # First acceptable value in a fixed simplicity order. Preserve passive positivity.
    for i,e in enumerate(spec["elements"]):
        for key in ("initial","value","vf","on","off","tau"):
            old = e.get(key)
            if old is None:
                continue
            values = [0.,1.,-1.,.5,-.5,.25,.125,2.]
            for candidate in values:
                if candidate == old:
                    break
                if key in {"on","vf"} and candidate < 0:
                    continue
                if (key in ("off","tau") or (key=="value" and e["kind"] in {"C","R","L"})) and candidate<=0:
                    continue
                s = copy.deepcopy(spec)
                s["elements"][i][key] = candidate
                if preserves(s):
                    spec = s
                    break
    for name in list(spec["gates"]):
        for candidate in ([[0.,.5]], [[.125,.625]]):
            if spec["gates"][name] == candidate:
                break
            s = copy.deepcopy(spec)
            s["gates"][name] = candidate
            if preserves(s):
                spec = s
                break
    for i,e in enumerate(spec["elements"]):
        if e["kind"]=="CQ":
            j=0
            while len(spec["elements"][i]["curve"])>2 and j<len(spec["elements"][i]["curve"]):
                proposal=copy.deepcopy(spec)
                curve=proposal["elements"][i]["curve"]
                del curve[j]
                if curve[0][0] <= 0. <= curve[-1][0] and preserves(proposal):
                    spec=proposal
                else:
                    j+=1
        if e["kind"]=="K":
            for j in range(len(e["matrix"])):
                for k in range(j):
                    proposal=copy.deepcopy(spec)
                    matrix=proposal["elements"][i]["matrix"]
                    matrix[j][k]=matrix[k][j]=0.
                    if preserves(proposal):
                        spec=proposal
    return prune(spec),tries
