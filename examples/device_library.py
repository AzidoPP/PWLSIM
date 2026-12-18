"""Registered devices on the core API: an IGBT chopper leg and a saturated NPN switch."""
import pwlsim as P
from pwlx.devices import add_device, describe

c = P.Circuit("devices example")
c.V("Vbus", "bus", "0", 100.)
c.R("Rload", "bus", "c", 10.)
add_device(c, "igbt", "Q1", "c", "0", "g", vce0=1.2, rce=0.02, dvf=1.5, dron=0.01)
c.V("Vdrv", "drv", "0", 5.)
c.R("Rb", "drv", "b", 4.3e3)
c.R("Rc", "bus", "k", 10e3)
add_device(c, "npn", "Q2", "k", "b", "0", bf=50, vbe=0.7, vbc=0.5)
r = P.Simulator(c, 1e-3, {"g": [(0., 0.5e-3)]}, precision='required').transient(0.25e-3)
print(r.value("v(c)", "end"), r.value("v(k)", "end"))      # 1.2 + 0.02 i_c and v_ce(sat) = 0.2 V
print(describe("igbt"))
