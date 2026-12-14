"""Port signs, line-to-output response and input/output driving-point impedances."""

from tests.support.numeric import finite_max
from ._support import np, run
from .test_feedback import closed_form, network
from pwlx.smallsignal import Source, linearize
from pwlx.smallsignal.examples.buck_loop import buck_loop, example


def port_reference(f, harmonics):
    """Convolve the PWM gate with inductor current. A displaced turn-off adds
    I_L(DT) delta_d to input current. The loaded filter gives Zout=Zo/(1+Zoyi)
    divided by (1+loop). Line forcing has the unperturbed gate's Fourier coefficients."""
    duty, vg, period, ind = .38, 12., 10e-6, 22e-6
    gain, lint = 500., 200.
    k = np.arange(-harmonics, harmonics+1)
    nz = k != 0
    carrier = 2j*np.pi*k/period
    phase = np.exp(2j*np.pi*k*duty)
    pulse = duty*np.sinc(k*duty)*np.exp(-1j*np.pi*k*duty)
    loaded, comp, _, _, _ = network(carrier[nz], "II")
    sense = vg*loaded*comp
    bias = np.sum(sense*pulse[nz]*phase[nz]).real/(gain*lint)
    iedge = vg*duty/2.4 - bias + np.sum(vg*pulse[nz]*phase[nz]*(1-loaded)/(carrier[nz]*ind)).real
    zout, aud, zin = [], [], []
    for hz in f:
        s = 2j*np.pi*hz
        loaded_k, comp_k, *_ = network(s+carrier, "II")
        p0, c0, yi, zo, _ = network(s, "II")
        loop, *_ = closed_form(hz, "II", harmonics)
        den = (vg*p0*c0)*(1+1/loop)
        dg = -np.sum(loaded_k*comp_k*pulse*phase)/den
        vsw = pulse + vg*dg/phase
        vo = loaded_k*vsw
        il = (vsw-vo)/((s+carrier)*ind)
        zin.append(1/(np.sum(pulse.conj()*il)+iedge*dg))
        aud.append(vo[harmonics])
        zout.append(zo/(1+zo*yi)/(1+loop))
    return np.array([zout, aud, zin])


def test_regulated_ports():
    """Baseband output impedance, line susceptibility and input impedance from
    independent harmonic KCL, including both sideband mixing and the moving input-current edge."""
    _, model = example()
    f = [14., 1800., 20000., 48200.]
    measured = [model.impedance(f, injection="load", voltage="output", current="port_current"),
                model.transfer("line", "output", f),
                model.impedance(f, injection="line", voltage="supply", current="draw")]
    coarse = port_reference(f, 12000)
    fine = port_reference(f, 24000)
    # The i_L edge uses a differentiated pulse train. Its symmetric Fourier tail is O(1/N).
    ref = 2*fine - coarse
    return np.max(abs(np.array(measured)/ref-1)), 1e-9


def test_low_frequency_ports():
    """At low frequency, small ripple and negligible controller loading the ideal
    regulated input obeys dIin/dVg=-P/Vg^2. For the averaged LC filter the closed
    output impedance is Zplant/(1+Gloop), line-to-output is D*plant/(1+Gloop).
    Compare those approximations as well as the sign of the measured resistance."""
    duty, vg = .38, 12.
    deviations = []
    for ratio in (1., .5, .25):
        sim, readouts = buck_loop(period=10e-6*ratio)
        orbit = sim.steady_state()
        model = linearize(orbit, {"line": Source("Vg"), "load": Source("Sink")}, readouts)
        # Ripple power is quadratic in switching period, and low-frequency loop lag is
        # linear in excitation frequency. Scale f with T^2 to approach both limits together.
        hz = .5 * ratio**2
        loaded, comp, yi, zo, _ = network(2j*np.pi*hz, "II")
        loop = vg*loaded*comp
        z = model.impedance(hz, injection="load", voltage="output", current="port_current")
        line = model.transfer("line", "output", hz)
        zin = model.impedance(hz, injection="line", voltage="supply", current="draw")
        assert zin.real < 0.
        target = -vg**2/(-orbit.power("Vg"))
        deviations.append(abs(zin/target-1))
        output_error = abs(z/(zo/(1+zo*yi)/(1+loop))-1)
        line_error = abs(line/(duty*loaded/(1+loop))-1)
        assert output_error < .0002 and line_error < .0013
    orders = np.log2(np.asarray(deviations[:-1])/deviations[1:])
    return finite_max(abs(orders-2)), .18, (
        f"Zin={zin.real:.6g}{zin.imag:+.3g}j ohm, -Vg^2/P={target:.6g} ohm, "
        f"finest Zin/Zout/line errors={deviations[-1]:.3g}/{output_error:.3g}/{line_error:.3g}")


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
