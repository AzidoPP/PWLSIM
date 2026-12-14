"""Nonlinear port measurements with coherent sine-source and sine-current injection."""

from tests.support.numeric import finite_max
from ._support import np, run
from pwlx.smallsignal import Source, linearize
from pwlx.smallsignal.examples.buck_loop import buck_loop


def measure(sim, orbit, source, amplitude, subdivisions, warm_cycles, start=None):
    """Midpoint-hold the source. Integrate the actual circuit waveform against exp(-jwt)
    over 32 clock periods using the engine's transient Fourier integral on each time slice."""
    nclock, period = 32, sim.T
    ft = 1/nclock
    nominal = 12. if source == "Vg" else 0.
    x, key, gv = (orbit.x0, orbit.key_start, orbit.gv0) if start is None else start
    names = ["v(out)", "Vg.i"] if source == "Vg" else ["v(out)"]
    phasors = np.zeros(len(names), complex)
    # The clock and the nominal variable trip lie at bin centres. A small displacement
    # of the comparator edge therefore sees the same source level on either side.
    edges = np.r_[0., (np.arange(subdivisions)+.5)/subdivisions, 1.]
    centres = np.arange(subdivisions+1)/subdivisions
    for cycle in range(warm_cycles + nclock):
        record = cycle >= warm_cycles
        for left, right, centre in zip(edges[:-1], edges[1:], centres):
            theta = 2*np.pi*ft*(cycle+centre)
            sim.ckt.set(source, nominal + amplitude*np.cos(theta))
            res = sim.transient(right*period, t0=left*period, x0=x, key0=key, gv0=gv,
                                record=record, nsamp=1)
            if record:
                x, key, gv = res.x1, res.final_key, res.final_gv
                rotation = np.exp(-2j*np.pi*ft*(cycle+left))
                for j, name in enumerate(names):
                    phasors[j] += 2*rotation*res.fourier(name, 1, T=nclock*period)[1]
            else:
                x, key, gv = res["x"], res["key"], res["gv"]
    sim.ckt.set(source, nominal)
    actual_drive = amplitude*np.sinc(ft/subdivisions)
    return phasors/actual_drive, (x, key, gv)


def test_nonlinear_port_injection():
    """Use the actual closed-loop transient and its PWM comparator. Three staggered
    source meshes resolve the sinusoid. Halve the amplitude on the two finer meshes
    and extrapolate both axes to remove the leading hold and amplitude errors."""
    sim, outputs = buck_loop(duty=.375)
    orbit = sim.steady_state(tol=1e-11)
    model = linearize(orbit, {"line": Source("Vg"), "load": Source("Sink")}, outputs)
    f = 1/(32*sim.T)
    zl = model.impedance(f, injection="line", voltage="supply", current="draw")
    zo = model.impedance(f, injection="load", voltage="output", current="port_current")
    audio = model.transfer("line", "output", f)
    errors = []
    orders = []
    for source, amp, expected in (("Vg", .006, [audio, -1/zl]), ("Sink", .001, [-zo])):
        meshes, state = [], None
        for amplitude, divisions in ((amp, (8, 16, 32)), (amp/2, (16, 32))):
            gains = []
            for n in divisions:
                h, state = measure(sim, orbit, source, amplitude, n, 96 if gains else 256, state)
                gains.append(h)
            if len(gains) == 3:
                orders.extend(np.log2(abs((gains[0]-gains[1])/(gains[1]-gains[2]))))
            meshes.append((4*gains[-1]-gains[-2])/3)
        result = (4*meshes[1]-meshes[0])/3
        errors.append(np.max(abs(result/expected-1)))
    assert finite_max(abs(np.array(orders)-2)) < .05, orders
    return finite_max(errors), 7e-8, f"3/6 mV line, 0.5/1 mA load, mesh orders={min(orders):.3f}..{finite_max(orders):.3f}"


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
