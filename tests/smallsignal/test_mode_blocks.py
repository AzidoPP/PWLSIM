import pwlsim as P
from pwlx.smallsignal import ModeBlockError, Source, floquet, linearize


def _orbit(kind):
    """an RC driven through a rate limiter or a clamped integrator by a switched 1 V source (periodic orbit)"""
    c = P.Circuit()
    c.V("V", "a", "0", 1.0)
    c.SW("S", "a", "b", 1e-3, 1e6, "g")
    c.R("Rb", "b", "0", 1.0)
    if kind == "rate":
        c.RateLimiter("blk", "v(b)", 2e3, 2e3)
    else:
        c.Integrator("blk", "v(b) - 0.5", gain=1e3, lower=-0.2, upper=0.2)
    c.G("Gc", "0", "o", {"blk.y0": 1.0})
    c.R("Ro", "o", "0", 1.0)
    c.C("Co", "o", "0", 1e-4)
    return P.Simulator(c, 1e-3, {"g": [(0.0, 0.5e-3)]}).steady_state(tol=1e-11, nsamp=20)


def test_mode_blocks_refused():
    """small signal of a circuit with a rate limiter or a clamped integrator is refused by name (ModeBlockError):
    the model is built from the network rows, which do not see the blocks' modes"""
    for kind in ("rate", "clamp"):
        orbit = _orbit(kind)
        for call in (lambda: floquet(orbit), lambda: linearize(orbit, {"v": Source("V")}, {"o": "v(o)"})):
            try:
                call()
            except ModeBlockError as err:
                assert "blk" in str(err) or "mode blocks" in str(err), err
            else:
                raise AssertionError("%s: small signal of a mode block not refused" % kind)
    return 0.0, 0.0
