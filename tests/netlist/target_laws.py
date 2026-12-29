"""Read scalar laws from emitted target text for the export tests; no external programs."""
import ast
import bisect
import math
import operator
import re


def logical(text):
    return re.sub(r"\r?\n\+\s*", " ", text).splitlines()


def _arithmetic(n):
    if isinstance(n, ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ("min","max"):
        return (min if n.func.id=="min" else max)(_arithmetic(a) for a in n.args)
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.UnaryOp):
        return {ast.USub:operator.neg,ast.UAdd:operator.pos}[type(n.op)](_arithmetic(n.operand))
    if isinstance(n, ast.BinOp):
        op = {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}[type(n.op)]
        return op(_arithmetic(n.left),_arithmetic(n.right))
    if isinstance(n, ast.Compare):
        op = {ast.Gt:operator.gt,ast.Lt:operator.lt,ast.GtE:operator.ge,ast.LtE:operator.le}[type(n.ops[0])]
        return op(_arithmetic(n.left),_arithmetic(n.comparators[0]))
    if isinstance(n, ast.BoolOp) and isinstance(n.op,ast.Or):
        return any(_arithmetic(x) for x in n.values)
    raise AssertionError(ast.dump(n))


def _conditional(s):
    s = s.strip()
    depth, mark = 0, None
    for i,ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and i == len(s)-1 and s.startswith("("):
                # Check that the opening parenthesis encloses this entire expression.
                j = 0
                for k,c in enumerate(s):
                    j += (c=="(")-(c==")")
                    if j == 0:
                        break
                if k == i:
                    return _conditional(s[1:-1])
        elif depth == 0 and ch == "?":
            mark = i
        elif depth == 0 and ch == ":" and mark is not None:
            return _conditional(s[mark+1:i] if _conditional(s[:mark]) else s[i+1:])
    return _arithmetic(ast.parse(s,mode="eval").body)


def ng_behavior(expr, voltages, currents=None, time=0.):
    """Interpret the emitted comparisons and real arithmetic independently of netlist expressions."""
    def probe(m):
        if m[1] == "i":
            return repr(currents[m[2]])
        a,_,b = m[2].partition(",")
        return repr(voltages.get(a,0.)-voltages.get(b,0.))
    s = re.sub(r"\b([vi])\((\w+(?:,\w+)?)\)",probe,expr).replace("||"," or ")
    return _conditional(re.sub(r"\btime\b",repr(time),s))


def _attrs(fields):
    return dict(s.split("=",1) for s in fields if "=" in s)


def _xy(p):
    return [(float(p[f"X{i}"]),float(p[f"Y{i}"])) for i in range(int(p["NSEG"])+1)]


def _linear(points,x,hold):
    i = bisect.bisect_right([t for t,_ in points],x)-1
    if hold and i < 0:
        return points[0][1]
    if hold and i == len(points)-1:
        return points[-1][1]
    i = min(max(i,0),len(points)-2)
    (x0,y0),(x1,y1) = points[i:i+2]
    return y0+(x-x0)*(y1-y0)/(x1-x0)


def _independent(fields,time):
    mode = fields[3]
    if mode == "DC":
        return float(fields[4])
    p = _attrs(fields[4:])
    if mode == "PWL":
        return _linear(_xy(p),time,True)
    delay = float(p.get("DELAY",p.get("TDELAY",0)))
    u = time-delay
    f = float(p["FREQ"])
    if mode in ("COS","SIN"):
        y = float(p["VOFFSET"])
        if u >= 0. or p["OFF_UNTIL_DELAY"] == "NO":
            fn = math.cos if mode=="COS" else math.sin
            y += float(p["APEAK"])*math.exp(-float(p["DAMP_COEF"])*u)*fn(math.tau*f*u)
        return y
    lo,hi = float(p["V1"]),float(p["V2"])
    if u < 0. and p["OFF_UNTIL_DELAY"] == "YES":
        return lo
    phase = (u*f) % 1.
    if mode == "PUL":
        return hi if phase < float(p["DRATIO"]) else lo
    assert mode=="SAW",mode
    return lo+(hi-lo)*phase


def simplis_model(text, device):
    """parameters of the model that the device of a SIMPLIS deck names"""
    cards = {f[0]: f for f in map(str.split, logical(text)) if f}
    models = {f[1]: f for f in map(str.split, logical(text)) if f and f[0] == ".MODEL"}
    return _attrs(next(models[x] for x in cards[device] if x in models)[3:])


def simplis_source(text, source, times):
    """Propagate known voltage differences through generated signal sources and their buffers."""
    lines = logical(text)
    devname = re.search(r'\* element "'+source+r'" = (\S+)',text)[1]
    models = {f[1]:_attrs(f[3:]) for f in map(str.split,lines) if f and f[0]==".MODEL"}
    cards = [f for f in map(str.split,lines) if f and f[0][0] in "VHGEFI!"]
    main = next(f for f in cards if f[0]==devname)
    values=[]
    for t in times:
        nodes,currents = {"0":0.},{}
        def law(f):
            kind=f[0][0]
            if kind in "VI":
                return _independent(f,t)
            if kind in "EG":
                return (nodes[f[3]]-nodes[f[4]])*float(f[5])
            return currents[f[3]]*float(f[4])
        for _ in range(len(cards)+1):
            for f in cards:
                kind=f[0][0]
                a,b=f[1:3]
                try:
                    if kind=="!":
                        currents[f[0]]=_linear(_xy(models[f[3]]),nodes[a]-nodes[b],False)
                    elif kind in "VEH":
                        val=law(f)
                        if b in nodes:
                            nodes[a]=nodes[b]+val
                        elif a in nodes:
                            nodes[b]=nodes[a]-val
                except KeyError:
                    continue
        values.append(law(main))
    return values
