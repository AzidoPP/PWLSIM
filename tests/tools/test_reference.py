"""Analytic checks of the reference solver without loading the engine."""
import math
import unittest

from tools._runtime import TMP, environment
environment(TMP)
import numpy as np
from tools.diff.reference import Mode,Reference
from tools.diff.circuits import element


class ReferenceTest(unittest.TestCase):
    def test_surface_return_inside_first_cell(self):
        a=np.array([[0.,1.,0.],[0.,0.,2.],[0.,0.,0.]])
        mode=Mode(a,np.eye(3),[((0,"return"),np.array([1.,0.,0.]))],1.)
        for level in (0,1):
            root,_=Reference.first_event(mode,np.array([0.,-.01,1.]),1.,level)
            self.assertAlmostEqual(root,.01,places=13)

    def test_excursion_between_negative_endpoints(self):
        w=2*math.pi
        threshold=1.-1e-6
        a=np.array([[0.,-w,0.],[w,0.,0.],[0.,0.,0.]])
        m=Mode(a,np.eye(3),[((0,"cross"),np.array([0.,1.,-threshold]))],1.)
        for level in (0,1):
            root,labels=Reference.first_event(m,np.array([1.,0.,1.]),1.,level)
            self.assertAlmostEqual(root,math.asin(threshold)/w,places=12)
            self.assertEqual(labels,[(0,"cross")])

    def test_rc_with_voltage_source(self):
        # v=2(1-exp(-t/RC)); integrate v and v² in closed form.
        k = 1/(1.5*.25)
        ref = Reference(dict(period=1.,gates={},elements=[
            element("V","V","p","0",value=2.),element("R","R","p","a",value=1.5),
            element("C","C","a","0",value=.25)]))
        orbit = ref.period(ref.initial,1)
        ts = np.arange(21)/21
        m = ref.measurements(orbit,ts,1)
        j = ref.observables.index("C.v")
        np.testing.assert_allclose(m["samples"][:,j],2*(1-np.exp(-k*ts)),rtol=0.,atol=2e-14)
        self.assertAlmostEqual(m["integral"][j],2*(1+math.expm1(-k)/k),places=13)
        self.assertAlmostEqual(m["integral_sq"][j],4*(1+2*math.expm1(-k)/k-math.expm1(-2*k)/(2*k)),places=13)
        self.assertAlmostEqual(ref.settle()[0][0],2.,places=12)

    def test_diode_and_charge_breakpoint(self):
        # A constant current charges 1 F until v=.3, then 2 F until v=.5.
        # At v=.5 the diode conducts through 1 ohm and v tends to 1.5.
        ref = Reference(dict(period=1.,gates={},elements=[
            element("I","I","0","a",value=1.),element("CQ","C","a","0",curve=[[0.,0.],[.3,.3],[1.3,2.3]]),
            element("D","D","a","0",vf=.5,on=1.,off=None,tau=None)]))
        orbit = ref.period(ref.initial,1)
        np.testing.assert_allclose([e[0] for e in orbit.events],[.3,.7],rtol=0.,atol=8e-15)
        self.assertEqual([e[3] for e in orbit.events],[(("CQ segment up","C"),),(("diode on","D"),)])
        v = 1.5-math.exp(-.3/2)
        self.assertAlmostEqual(orbit.final[0],.3+2*(v-.3),places=13)

    def test_coupled_inductors(self):
        # Equal inductances on equal shunt resistors split into common/differential L±M modes.
        ref = Reference(dict(period=.4,gates={},elements=[
            element("L","L1","a","0",value=1.,initial=1.),
            element("L","L2","b","0",value=1.,initial=0.),
            element("R","R1","a","0",value=2.),element("R","R2","b","0",value=2.),
            dict(kind="K",name="K",members=["L1","L2"],matrix=[[1.,.25],[.25,1.]])]))
        common,diff = (math.exp(-.8/l) for l in (1.25,.75))
        np.testing.assert_allclose(ref.period(ref.initial,1).final,[(common+diff)/2,(common-diff)/2],
                                   rtol=0.,atol=3e-15)

    def test_stored_charge_snap_off(self):
        # The on current is -1/2 A. q(t) = .2 exp(-t/.2) - .1 until its first zero.
        ref = Reference(dict(period=1.,gates={},elements=[
            element("V","V","b","0",value=-1.),element("R","R","b","a",value=1.),
            element("D","D","a","0",vf=0.,on=1.,off=None,tau=.2,initial=.1)]))
        orbit = ref.period(ref.initial,1)
        self.assertEqual(len(orbit.events),1)
        self.assertAlmostEqual(orbit.events[0][0],.2*math.log(2.),places=13)
        self.assertEqual(orbit.events[0][3],(("diode off (q=0)","D"),))
        self.assertEqual(orbit.final.tolist(),[0.])

    def test_ideal_freewheel_cutset(self):
        # Gate on: L di/dt=4-1-i. Gate off: L di/dt=-1-i while i stays positive.
        ref = Reference(dict(period=.1,gates={"g":[[0.,.5]]},elements=[
            element("V","V","p","0",value=4.),element("SW","S","p","h",on=0.,off=None,gate="g"),
            element("D","D","0","h",vf=0.,on=0.,off=None,tau=None),
            element("L","L","h","x",value=.25,initial=1.),element("R","R","x","o",value=1.),
            element("V","Vo","o","0",value=1.)]))
        decay=math.exp(-.05/.25)
        at_edge = 3.-2.*decay
        measured=ref.period(ref.initial,1)
        self.assertAlmostEqual(measured.final[0],-1.+(at_edge+1.)*decay,places=13)
        self.assertEqual(measured.events[0][2],(("D",0,1),("S",1,0),("gate:g",1,0)))


if __name__=="__main__":
    unittest.main()
