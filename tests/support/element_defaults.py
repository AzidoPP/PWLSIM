# -*- coding: utf-8 -*-
"""Test-only shim.  pwlsim has no default parasitics: Circuit.SW needs ron and roff, Circuit.D needs vf, ron and
roff, Circuit.mosfet needs coss, body (with vf, ron, roff) and roff.  The tests in this folder build their circuits with
the element values SW/D: ron 1e-3 Ohm, roff 1e9 Ohm, D: vf 0 V; mosfet: roff 1e9 Ohm, body vf 0.7 V / ron 10 mOhm /
roff 1e9 Ohm; install() makes them the defaults for the test process only.  Nothing in the package imports this."""
import pwlsim as P

_VALUES = dict(sw_ron=1e-3, sw_roff=1e9, d_vf=0.0, d_ron=1e-3, d_roff=1e9, m_roff=1e9,
            body=dict(vf=0.7, ron=10e-3, roff=1e9, tau=None))


def install():
    C = P.Circuit
    if getattr(C, '_test_element_defaults', False):
        return
    sw0, d0, m0 = C.SW, C.D, C.mosfet

    def SW(self, name, n1, n2, ron=_VALUES['sw_ron'], roff=_VALUES['sw_roff'], gate=None):
        return sw0(self, name, n1, n2, ron, roff, gate)

    def D(self, name, a, k, vf=_VALUES['d_vf'], ron=_VALUES['d_ron'], roff=_VALUES['d_roff'], tau=None, q0=0.0):
        return d0(self, name, a, k, vf, ron, roff, tau=tau, q0=q0)

    def mosfet(self, name, d, s, gate, ron, coss=None, body=None, roff=_VALUES['m_roff']):
        if body is not None:
            b = dict(_VALUES['body'])
            b.update(body)
            body = b
        return m0(self, name, d, s, gate, ron, coss, body, roff)

    C.SW, C.D, C.mosfet = SW, D, mosfet
    C._test_element_defaults = True


install()
