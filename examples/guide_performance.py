"""Cost of a solve: what is built once per circuit structure, what a changed source value keeps, what a changed element
value rebuilds, how to read the counters, and how to keep memory small.

usage: python -B guide_performance.py"""
import pwlsim as P

T = 20e-6


def buck():
    c = P.Circuit("buck")
    c.V("Vin", "in", "0", 12.0)
    c.SW("Sh", "in", "sw", 0.01, P.INF, gate="hi")
    c.SW("Sl", "sw", "0", 0.01, P.INF, gate="lo")
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 10e-6)
    c.R("RL", "out", "0", 4.0)
    return c


def main():
    sim = P.Simulator(buck(), T, {"hi": [(0.0, 0.4 * T)], "lo": [(0.4 * T, T)]}, precision='required')
    first = sim.steady_state()
    built = sim.stats["n_alg"]                        # configuration structures built so far
    print("PASS %-26s first solve builds %d configurations (switch states)" % ("cold solve", built))

    # a V or I source value changes without rebuilding anything: the configurations, exponentials and
    # factorizations are reused (warm start: the previous orbit's start state)
    sim.ckt.set("Vin", 10.0)
    second = sim.steady_state(x0=first.x0, key0=first.key_start)
    assert sim.stats["n_alg"] == built
    assert abs(second.avg("v(out)") - 0.4 * 10.0 * 4.0 / 4.01) < 1e-9
    print("PASS %-26s a changed source value built no configuration (%d in total)" % (
        "source value kept the caches", built))

    # a changed passive value is a different circuit structure: the Simulator recompiles at the next call and
    # builds its configurations again
    sim.ckt.set("RL", 2.0)
    third = sim.steady_state(x0=second.x0, key0=second.key_start)
    assert abs(third.avg("v(out)") - 0.4 * 10.0 * 2.0 / 2.01) < 1e-9
    assert sim.stats["n_alg"] == 2 * built
    print("PASS %-26s configurations built so far: %d" % ("passive value rebuilt", sim.stats["n_alg"]))

    # record=False returns (x0, key, info) without recording waveforms or exact integrals
    x0, key, info = sim.steady_state(record=False)
    assert abs(x0[1] - third.x0[1]) < 1e-9 * abs(third.x0[1]) and info["iterations"] >= 0
    # nsamp: uniform samples per period of the record (default 1000); it costs time and memory per sample
    small = sim.steady_state(nsamp=50)
    assert len(small.samples("v(out)")[0]) == 50
    # memory and counters
    assert sim.backend_stats()["fallback"] == {}          # no call left the selected backend
    print("PASS %-26s configurations resident %d, no backend fallback" % ("counters", sim.cache_stats()["configs"]))
    sim.clear_cache()                                    # releases the configuration data; results stay valid
    assert abs(small.avg("v(out)") - third.avg("v(out)")) < 1e-9


if __name__ == "__main__":
    main()
