"""Generated rational expressions, complete-deck mutations and independent network topologies."""
import math
import random
from fractions import Fraction
from pathlib import Path

import numpy as np

from .checks import agree, bits, close, run
import pwlsim as P
from pwlx.netlist import NetlistSyntaxError, elaborate, evaluate, parse, parse_expression, to_circuit, write
from pwlx.netlist._engine_access import compiled_matrices

CORPUS = Path(__file__).resolve().parent/"corpus"


def rational_expressions():
    """Exact rational arithmetic is the oracle. Propagate the absolute rounding scale through
    each operation's derivative so subtraction of two large, nearly equal operands is assessed in their units."""
    rng = random.Random(432542)
    leaves = [("1M",Fraction(1,1000)),("1MEG",Fraction(1000000)),("2.5e-1",Fraction(1,4)),
              ("x",Fraction(-3,2)),("y",Fraction(4)),("5",Fraction(5)),("0",Fraction(0))]
    def make(n):
        if n == 0 or rng.random()<.28:
            s,x=rng.choice(leaves)
            return s,x,abs(x)
        a,x,sx=make(n-1)
        b,y,sy=make(n-1)
        op=rng.choice("+-*/^")
        if op=="/" and y==0:
            op="+"
        if op=="^":
            j=rng.randrange(1,4)
            return f"({a})^{j}", x**j, j*abs(x)**(j-1)*sx+abs(x**j)
        opfunc={"+":Fraction.__add__,"-":Fraction.__sub__,"*":Fraction.__mul__,"/":Fraction.__truediv__}
        v=opfunc[op](x,y)
        propagated=(sx+sy if op in "+-" else abs(y)*sx+abs(x)*sy if op=="*" else
                    (sx+abs(v)*sy)/abs(y))
        return f"({a}{op}{b})",v,propagated+abs(v)
    worst=0.
    for _ in range(2400):
        expr,value,scale=make(3)
        ans=evaluate(parse_expression(expr),{"x":-1.5,"y":4.})
        ref=float(value)
        err=abs(ans-ref)/(float(scale) or 1.)
        assert err <= 4*np.finfo(float).eps,(expr,ans,ref,err)
        worst=max(worst,err)
    return worst


def corpus_fuzz():
    """Every corpus file seeds token, line and Unicode mutations; outcomes are typed ASTs or syntax errors."""
    rng=random.Random(1212402)
    decks=[p.read_text(encoding="utf-8") for p in sorted(CORPUS.glob("*.cir"))]
    atoms=['\0','3e+400','"','\n+ ','.ends','{}','*','/','\r\n','1M','__import__','Ω','\u2028',
           '\ud800','a:b','(,)',"'",'\t','AC',' ','+',';', '$','-']
    for i in range(36000):
        s=decks[i%len(decks)]
        for _ in range(rng.randint(1,5)):
            a=rng.randrange(len(s)+1)
            b=min(len(s),a+rng.randrange(10))
            inserted=rng.choice(atoms)
            if rng.randrange(5)==0:
                inserted=s[rng.randrange(max(1,len(s))):][:rng.randrange(1,22)]
            s=s[:a]+inserted+s[b:]
        try:
            parse(s)
        except NetlistSyntaxError:
            pass
    return 0


def _network(seed):
    rng=random.Random(seed)
    count=rng.randint(2,5)
    ns=[f"n{j}" for j in range(count)]
    calls=[("V","Ext source","bus",0,rng.uniform(1.,4.))]
    for j,n in enumerate(ns):
        calls.append(("R",f"ground:{j}",n,0,rng.uniform(3,11)))
        parent=rng.choice(["bus",*ns[:j]]) if j else "bus"
        calls.append(("R",f"path:{j}",parent,n,rng.uniform(1,5)))
        if rng.randrange(2):
            calls.append(("C",f"store:{j}",n,0,rng.uniform(1e-6,9e-6)))
    if seed%2:
        calls += [("L","P","bus",ns[0],.0002),("L","S",ns[1],0,.0003),
                  ("K","cross",["S","P"],[[.0003,-.00005],[-.00005,.0002]])]
    if seed%3==0:
        calls += [("XF","T",[("bus",ns[0],1.),("secondary",0,-2.)]),
                  ("R","termination","secondary",0,7.)]
    if seed%4==0:
        calls.append(("CQ","C(Q)",ns[1],0,[(-1.,-2e-6),(0.,0.),(.3,3e-7),(4.,9e-6)]))
    if seed%5==0:
        calls.append(("D","diode",ns[0],ns[-1],.4,.5,1000.))
    calls.append(("SW","contact","bus",ns[-1],.25,1000.,"Clock"))
    rng.shuffle(calls)
    c=P.Circuit(f"network {seed}")
    for fn,*args in calls:
        getattr(c,fn)(*args)
    return c,ns


def random_topologies():
    """Each nonsource node obeys sum of outgoing mean currents = 0.
    Normalize to circuit RMS current because individual reactive branch means can all vanish.
    Random graphs include K, XF, CQ, finite diodes, shuffled rows, and wrapped gates."""
    worst=0.
    for seed in range(24):
        c,nodes=_network(seed)
        T=100e-6
        gates={"Clock":[((seed%4)*T/8, (seed%4+5)*T/8)]}
        restored=to_circuit(elaborate(parse(write(c,period=T,gates=gates))))
        sa,sb=P.Simulator(c,T,gates),P.Simulator(restored,T,gates)
        for fn in (lambda s:s.transient(T,nsamp=11),lambda s:s.steady_state(nsamp=11,max_iter=50)):
            a,b=fn(sa),fn(sb)
            # a circuit vs its written-and-read copy: bars.TOOL_RESOLUTION of the signal's scale (tests/support/bars.py)
            agree(a.x0,b.x0,what="x0")
            agree(a.x1,b.x1,what="x1")
            assert (a.key0,a.key1)==(b.key0,b.key1)
            for key in (a.key0,a.key1):
                # matrices compiled from identical element data (values read back from their own text): exact
                for m,n in zip(compiled_matrices(sa,key),compiled_matrices(sb,key)):
                    bits(m,n)
            scale=max(a.rms({e.name+".i":1.}) for e in c.elements if e.kind not in ("K","XF"))
            for node in nodes:
                for x,y in zip(a.wave(f"v({node})"),b.wave(f"v({node})")):
                    agree(x,y,what=f"v({node})")
                currents=[]
                for e in c.elements:
                    if e.kind=="K":
                        continue
                    entries=[(*w[:2],f"{e.name}.w{j}.i") for j,w in enumerate(e.val)] if e.kind=="XF" else [
                        (e.n1,e.n2,e.name+".i")]
                    for u,v,sig in entries:
                        sign=int(node==u)-int(node==v)
                        if sign:
                            currents.append(sign*a.avg({sig:1.}))
                worst=max(worst,close(math.fsum(currents),0.,scale=scale))
    return worst


TESTS=[rational_expressions,corpus_fuzz,random_topologies]

if __name__ == "__main__":
    raise SystemExit(run(TESTS))
