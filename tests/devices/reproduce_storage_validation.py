"""Public mutation and rank-validation observations for the frozen engine."""

from .checks import error
import numpy as np
import pwlsim as P


def run_example():
    c = P.Circuit()
    c.CQ("cap", "p", 0, [(0,0),(1,1),(2,2)])
    c.V("v", "p", 0, 0)
    c.set("cap", [(0,0),(1,1),(2,.5)])
    result = P.ac_analysis(c, 1., {"v":1}, bias={"cap":1.5})
    print("Incremental F after Circuit.set", float((result.i("cap")[0]/(2j*np.pi)).real))
    for l in (1., 39e-6):
        c = P.Circuit()
        c.L("p", "a", 0, l)
        c.L("s", "b", 0, l)
        c.K("k", ["p","s"], [[l,l],[l,l]])
        try:
            P.Simulator(c, 1e-3)
        except (P.PWLError, np.linalg.LinAlgError) as exc:
            print(f"L={l:g} H, {type(exc).__name__}", str(exc))


if __name__ == "__main__":
    run_example()
