"""High-precision moments of the difference of two nearby lossless modes."""
from decimal import Decimal, localcontext

import numpy as np
import pwlsim as P


def beat_circuit(bits):
    c = P.Circuit()
    second = 1+2.**(-bits)
    for name,inductance in (("A",1.),("B",second)):
        c.L("L"+name,name,"0",inductance)
        c.C(name,name,"0",1.,v0=1.)
    return c,second


def moments(second_inductance,span,harmonics):
    """Real/imaginary elementary integrals at 70 digits before cancellation."""
    with localcontext() as ctx:
        ctx.prec = 70
        pi = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816")
        t = Decimal.from_float(span)
        a,b = Decimal(1), Decimal(1)/Decimal.from_float(second_inductance).sqrt()
        def exponential(rate):
            if rate==0:
                return t,Decimal(0)
            x = (rate*t).remainder_near(2*pi)
            sine,cosine = x,Decimal(1)
            s,c = sine,cosine
            for j in range(1,70):
                s *= -x*x/((2*j)*(2*j+1))
                c *= -x*x/((2*j-1)*(2*j))
                sine += s
                cosine += c
                if max(abs(s),abs(c))<Decimal("1e-68"):
                    break
            return sine/rate,(1-cosine)/rate
        cross = (exponential(a-b)[0]+exponential(a+b)[0])/2
        square = t+(exponential(2*a)[0]+exponential(2*b)[0])/2-2*cross
        area = exponential(a)[0]-exponential(b)[0]
        series = []
        for k in range(harmonics+1):
            shift = 2*pi*k/t
            aa,ab = exponential(a-shift),exponential(-a-shift)
            ba,bb = exponential(b-shift),exponential(-b-shift)
            parts = [float((aa[j]+ab[j]-ba[j]-bb[j])/(2*t)) for j in (0,1)]
            series.append(complex(*parts))
        return float(area),float(cross),float(square),np.array(series)
