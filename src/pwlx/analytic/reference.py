"""Closed forms for real second-order poles and affine two-state intervals."""
import math
from decimal import Decimal, localcontext

import numpy as np


def damped_terms(alpha, omega_squared, time):
    """Return the cosine-like and sine-like decaying solutions (second term in s)."""
    time = np.asarray(time, dtype=float)
    discriminant = alpha * alpha - omega_squared
    if discriminant > 0:
        beta = math.sqrt(discriminant)
        slow = -omega_squared / (alpha + beta)
        exp_slow = np.exp(slow * time)
        exp_ratio = np.exp(-2 * beta * time)
        return exp_slow * (1 + exp_ratio) / 2, -exp_slow * np.expm1(-2 * beta * time) / (2 * beta)
    omega = math.sqrt(-discriminant)
    decay = np.exp(-alpha * time)
    return decay * np.cos(omega * time), decay * time * np.sinc(omega * time / np.pi)


def scalar_response(alpha, omega_squared, initial, slope, time):
    """y and dy/dt for y'' + 2 alpha y' + omega_squared y = 0."""
    c, s = damped_terms(alpha, omega_squared, time)
    return c * initial + s * (slope + alpha * initial), c * slope - s * (
        omega_squared * initial + alpha * slope)


def transition2(matrix, time):
    """Cayley-Hamilton exponential for a 2 by 2 matrix and a scalar time."""
    matrix = np.asarray(matrix,dtype=float)
    a, b = matrix[0]
    c, d = matrix[1]
    alpha = -(a + d) / 2
    cosine, sine = damped_terms(alpha, a * d - b * c, time)
    return cosine * np.eye(2) + sine * (matrix + alpha * np.eye(2))


def affine_map(matrix, source, time):
    """Return Phi and d in x(t)=Phi x(0)+d for a constant affine interval."""
    matrix,source = np.asarray(matrix,dtype=float),np.asarray(source,dtype=float)
    n = len(source)
    if time==0:
        return np.eye(n),np.zeros(n)
    if n == 1:
        a = matrix[0, 0]
        return np.exp(matrix * time), source * (np.expm1(a * time) / a if a else time)
    if n == 2:
        phi = transition2(matrix, time)
        if np.linalg.norm(matrix,np.inf)*abs(time) < 0.25:
            # Integrating the affine series retains its first-order term when Phi is almost I.
            term = time*source
            offset = term.copy()
            for k in range(2,32):
                term = time*(matrix@term)/k
                updated = offset+term
                if np.array_equal(updated,offset):
                    break
                offset = updated
            return phi,offset
        a, b = matrix[0]
        c, d = matrix[1]
        if a * d != b * c:
            offset = np.linalg.solve(matrix, (phi - np.eye(2)) @ source)
        elif a + d:
            trace = a + d
            offset = time * source + (np.expm1(trace * time) - trace * time) / trace**2 * (matrix @ source)
        else:
            offset = time * source + time**2 / 2 * (matrix @ source)
        return phi, offset
    # The higher-order reference diagonalizes its own Kirchhoff equations.
    poles, modes = np.linalg.eig(matrix)
    if np.linalg.cond(modes) > 1e8:
        raise ValueError("ill-conditioned reference eigenbasis")
    exponential = np.exp(poles * time)
    integral = np.full_like(poles, time)
    np.divide(np.expm1(poles * time), poles, out=integral, where=poles != 0)
    phi = (modes * exponential) @ np.linalg.inv(modes)
    offset = modes @ (integral * np.linalg.solve(modes, source))
    phi, offset = np.real_if_close(phi, tol=500), np.real_if_close(offset, tol=500)
    if np.iscomplexobj(phi) or np.iscomplexobj(offset):
        raise ValueError("reference conjugate modes did not sum to a real map")
    return phi, offset


def decimal_map(matrix, source, time):
    """Evaluate the affine power series at 60 decimal digits for conditioned references."""
    n = len(source)
    with localcontext() as context:
        context.prec = 60
        aug = np.full((n+1, n+1), Decimal(0), dtype=object)
        for j, row in enumerate(matrix):
            for k, value in enumerate(row):
                aug[j, k] = Decimal.from_float(float(value))
            aug[j, -1] = Decimal.from_float(float(source[j]))
        aug *= Decimal.from_float(float(time))
        norm = max(sum(abs(v) for v in row) for row in aug)
        squares = 0
        while norm > Decimal("0.25"):
            norm /= 2
            squares += 1
        aug /= Decimal(2)**squares
        term = np.full_like(aug, Decimal(0))
        np.fill_diagonal(term, Decimal(1))
        series = term.copy()
        for k in range(1, 80):
            term = (term @ aug) / Decimal(k)
            series += term
            if max(abs(v) for v in term.flat) < Decimal("1e-59"):
                break
        else:
            raise ArithmeticError("decimal interval series did not converge")
        for _ in range(squares):
            series = series @ series
        return np.asarray(series[:n, :n], float), np.asarray(series[:n, -1], float)


def fixed_point(intervals, propagator=affine_map):
    """Compose affine maps in time order, then solve periodic closure."""
    n = len(intervals[0][1])
    phi, offset = np.eye(n), np.zeros(n)
    for matrix, source, duration in intervals:
        step, add = propagator(matrix, source, duration)
        phi, offset = step @ phi, step @ offset + add
    return np.linalg.solve(np.eye(n) - phi, offset), phi


def interval_coefficients(matrix, source, duration, initial):
    """Power-series coefficients of [x,1] in normalized time t/duration."""
    matrix,source,initial = (np.asarray(x,dtype=float) for x in (matrix,source,initial))
    scaled = duration * matrix
    coeff = duration * (matrix @ initial + source)
    scale = max(np.linalg.norm(initial, np.inf), np.linalg.norm(coeff, np.inf), np.finfo(float).tiny)
    terms = [initial, coeff]
    for k in range(2, 256):
        coeff = scaled @ coeff / k
        terms.append(coeff)
        ratio = np.linalg.norm(scaled, np.inf) / (k + 1)
        if ratio < 1 and np.linalg.norm(coeff, np.inf) * ratio / (1 - ratio) < 1e-18 * scale:
            break
    else:
        raise ValueError("reference moment series did not converge")
    values = np.zeros((len(terms), len(initial) + 1))
    values[:, :-1] = terms
    values[0, -1] = 1
    return values


def interval_moments(matrix, source, duration, initial):
    """Integrate [x,1] and its outer product by integrating polynomial coefficients."""
    values = interval_coefficients(matrix, source, duration, initial)
    j = np.arange(len(values))
    first = duration * (values.T @ (1 / (j + 1)))
    second = duration * (values.T @ (1 / (j[:, None] + j + 1)) @ values)
    return first, second


def polynomial_range(coefficients):
    """Enclose the extrema on [0,1] using the convex-hull property of the Bernstein basis."""
    degree = len(coefficients)-1
    bernstein = np.array([sum(coefficients[k]*math.comb(j,k)/math.comb(degree,k) for k in range(j+1))
                          for j in range(degree+1)])
    resolution = 1e-14*max(float(np.max(abs(bernstein))), np.finfo(float).tiny)
    def maximum(control):
        best = max(control[0], control[-1])
        pending = [control]
        while pending:
            values = pending.pop()
            if max(values) <= best+resolution:
                continue
            left, right = [values[0]], [values[-1]]
            while len(values) > 1:
                values = (values[:-1]+values[1:])/2
                left.append(values[0])
                right.append(values[-1])
            best = max(best, left[-1])
            pending.extend((np.array(left), np.array(right[::-1])))
        return best
    return -maximum(-bernstein), maximum(bernstein)


def real_pole_moments(matrix, source, duration, initial):
    """Exact affine moments for a stiff stable two-state interval with distinct real poles."""
    a, b = matrix[0]
    c, d = matrix[1]
    trace = a+d
    det = a*d-b*c
    fast = (trace-math.sqrt(trace**2-4*det))/2
    slow = det/fast
    equilibrium = -np.linalg.solve(matrix,source)
    delta = initial-equilibrium
    fast_weight = (matrix@initial+source-slow*delta)/(fast-slow)
    weights = np.array([np.r_[equilibrium,1.], np.r_[delta-fast_weight,0.], np.r_[fast_weight,0.]])
    rates = np.array([0.,slow,fast])
    def exp_integral(rate):
        result = np.full_like(rate,duration)
        return np.divide(np.expm1(rate*duration), rate, out=result, where=rate != 0)
    return weights.T@exp_integral(rates), weights.T@exp_integral(rates[:,None]+rates)@weights


def modal_moments(matrix, source, duration, initial):
    """Integrate an affine, diagonalizable stable system with a finite DC equilibrium."""
    rates, modes = np.linalg.eig(matrix)
    if np.linalg.cond(modes) > 1e8:
        raise ValueError("ill-conditioned reference moment eigenbasis")
    equilibrium = -np.linalg.solve(matrix,source)
    coefficients = np.linalg.solve(modes,initial-equilibrium)
    weights = np.zeros((len(rates)+1,len(initial)+1),complex)
    weights[0,:-1], weights[0,-1] = equilibrium,1.
    weights[1:,:-1] = (modes*coefficients).T
    rates = np.r_[0.,rates]
    def j(rate):
        return np.divide(np.expm1(rate*duration),rate,out=np.full_like(rate,duration),where=rate != 0)
    first = weights.T@j(rates)
    second = weights.T@j(rates[:,None]+rates)@weights
    for value in (first, second):
        if np.max(abs(value.imag)) > 1e-12*max(np.max(abs(value.real)),1e-300):
            raise ArithmeticError("conjugate moment terms did not sum to a real result")
    return first.real,second.real


def bisect_zero(function, left, right):
    """A sign bracket bisected down to adjacent representable times."""
    fl, fr = function(left), function(right)
    if fl == 0:
        return left
    if fr == 0:
        return right
    if fl * fr > 0:
        raise ValueError(f"reference root is not bracketed: {fl}, {fr}")
    for _ in range(64):
        mid = (left + right) / 2
        if mid == left or mid == right:
            break
        fm = function(mid)
        if fm == 0:
            return mid
        if (fm < 0) == (fl < 0):
            left, fl = mid, fm
        else:
            right = mid
    return (left + right) / 2
