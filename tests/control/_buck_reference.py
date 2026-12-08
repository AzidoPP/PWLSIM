"""Independent synchronous-buck KVL/KCL model in [iL, vo, Rf*if, vCf, Ki*int(error)].

The fifth derivative is Ki*(reference-vo). The first four equations do not depend on
the integral state. At an orbit its zero mean derivative fixes D=reference/line.
See THEORY.md for the switching-time derivative used in the sampled linearization.
"""
import math
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq


class BuckReference:
    def __init__(self, values, line=12.0, load=4.0, reference=5.0, step=0.0):
        self.period, self.line = values.period, line
        self.inductance, self.capacitance = values.inductance, values.capacitance
        self.reference = reference
        l, c, r = self.inductance, self.capacitance, values.sense_resistance
        ki = values.compensator.integral_gain
        z = 1/(2*math.pi*np.array(values.compensator.zeros_hz))
        p = 1/(2*math.pi*np.array(values.compensator.poles_hz))
        tau = sum(p)
        lf = r*np.prod(p)/tau
        self.a = np.array([[0, -1/l, 0, 0, 0],
                           [1/c, -1/(load*c), 1/(r*c), 0, 0],
                           [0, -r/lf, -r/lf, -r/lf, 0],
                           [0, 0, 1/tau, 0, 0],
                           [0, -ki, 0, 0, 0]])
        self.h = np.array([0, 0, ki*(np.prod(z)-np.prod(p))/tau, ki*(sum(z)-tau), 1])
        self.bias = reference*values.reference_feedforward
        self.off = np.array([0, -step/c, r/lf*reference, 0, ki*reference])
        self.on = self.off + np.array([line/l, 0, 0, 0, 0])
        self.m_on, self.m_off = self.matrix(self.on), self.matrix(self.off)

    def matrix(self, drive):
        m = np.zeros((6, 6))
        m[:5, :5], m[:5, 5] = self.a, drive
        return m

    def orbit(self, duty=None):
        d = self.reference/self.line if duty is None else duty
        first = expm(self.m_on*(d*self.period))
        last = expm(self.m_off*((1-d)*self.period))
        cycle = last @ first
        y = np.ones(6)
        y[:4] = np.linalg.solve(np.eye(4)-cycle[:4, :4], cycle[:4, 5])
        y[4] = 0
        y[4] = d - self.bias - self.h @ (first @ y)[:5]
        return y[:5]

    def cycle(self, x):
        """Locate the first rising ramp intersection for the monotone-crossing test orbit."""
        y = np.r_[x, 1]
        def guard(d):
            return d - self.bias - self.h @ (expm(self.m_on*(self.period*d)) @ y)[:5]
        d = brentq(guard, 0, 1, xtol=2e-15)
        middle = expm(self.m_on*(self.period*d)) @ y
        return (expm(self.m_off*(self.period*(1-d))) @ middle)[:5], d

    def tangent(self, parameter):
        """Differentiate the implicit crossing and both exact flows at the closed orbit."""
        t = self.period
        d = self.reference/self.line
        u, v = d*t, (1-d)*t
        x = self.orbit()
        xs = (expm(self.m_on*u) @ np.r_[x, 1])[:5]
        phi, psi = expm(self.a*u), expm(self.a*v)
        f_on, f_off = self.a @ xs + self.on, self.a @ xs + self.off
        hdot = self.h @ f_on - 1/t
        salt = np.eye(5) - np.outer(f_on-f_off, self.h)/hdot
        if parameter == "line":
            b_on, b_off = np.zeros(5), np.zeros(5)
            b_on[0] = 1/self.inductance
        elif parameter == "step":
            b_on = b_off = np.array([0, -1/self.capacitance, 0, 0, 0])
        else:
            raise ValueError(parameter)
        gu = expm(self.matrix(b_on)*u)[:5, 5]
        gv = expm(self.matrix(b_off)*v)[:5, 5]
        return psi @ salt @ phi, psi @ salt @ gu + gv
