"""A separate Padé propagation and positive-weight quadrature for auditing interval references."""
import math

import numpy as np
from scipy.linalg import expm


def augmented(matrix,source):
    n = len(source)
    out = np.zeros((n+1,n+1))
    out[:n,:n],out[:n,-1] = matrix,source
    return out


def pade_map(matrix,source,duration):
    result = expm(augmented(matrix,source)*duration)
    return result[:-1,:-1],result[:-1,-1]


def quadrature_moments(matrix,source,duration,initial,order):
    generator = augmented(matrix,source)
    start = np.r_[initial,1.]
    rates = np.linalg.eigvals(matrix)
    rotations = max(1,math.ceil(max(abs(rates.imag))*duration/(math.pi/2)))
    cuts = list(np.linspace(0.,duration,rotations+1))
    fastest = max(-rates.real)
    if fastest>0:
        cuts.extend(n/fastest for n in (1,4,16,64) if n/fastest<duration)
    cuts = sorted(set(cuts))
    nodes,weights = np.polynomial.legendre.leggauss(order)
    first,second = np.zeros_like(start),np.zeros_like(generator)
    for left,right in zip(cuts,cuts[1:]):
        width = (right-left)/2
        time = (left+right)/2+width*nodes
        values = np.array([expm(generator*t)@start for t in time])
        first += width*(weights@values)
        second += width*(values.T@(weights[:,None]*values))
    return first,second
