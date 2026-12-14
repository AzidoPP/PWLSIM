"""Independent frequency/parameter grids with fixed physical scaling and analytic references."""

from tests.support.numeric import finite_max
from ._support import np, run
import pwlsim as P
from pwlx.smallsignal import Edge, Source, Threshold, floquet, linearize
from pwlx.smallsignal.examples.peak_current import current_mode


def test_pwm_filter_grid():
    """An ideal PWM modulator followed by a passive filter acts as a known mixer and
    a fixed LTI impedance divider. Sweep clock time, impedance scaling, damping,
    resonance relative to clock, ESR, pulse width and origin. Use relative error
    on each nonzero gain. At exact PWM zeros the finite resonant waveform cancels
    in the Fourier integral, so use absolute error in V/V (Q up to 58)."""
    errors = []
    integral_errors = []
    pairwise = []
    cases = 0
    largest, where = 0., ""
    null_error = 0.
    total = 0
    for j, ratio in enumerate((.035, .13, .49, .91, 1., 1.63)):
        for i, quality in enumerate((.24, .707, 2.4, 13., 58.)):
            for pick in (0, 1):
                period = (2e-7, 1e-5, .003)[(j+i+pick) % 3]
                impedance = (.21, 12., 3700.)[(j+2*i+pick) % 3]
                omega = 2*np.pi*ratio/period
                ind, cap, load = impedance/omega, 1/(omega*impedance), quality*impedance
                esr = (0. if pick == 0 else .035)*impedance
                duty = (.071, .23, .5, .69, .94)[(j+i+2*pick) % 5]
                origin = (.0, .173, .62)[(2*j+i+pick) % 3]
                c = P.Circuit()
                c.V("V", "g", "0", 5.)
                c.SW("H", "g", "sw", 0., np.inf, "h")
                c.SW("F", "0", "sw", 0., np.inf, "l")
                c.L("L", "sw", "out", ind)
                c.C("C", "cap" if esr else "out", "0", cap)
                if esr:
                    c.R("ESR", "out", "cap", esr)
                c.R("Load", "out", "0", load)
                gates = P.pwm(period, duty, phase=origin*period, hi="h", lo="l")
                orbit = P.Simulator(c, period, gates, steps=32).steady_state(orbit="any", n_init=0, nsamp=2)
                m = linearize(orbit, {"line": Source("V"), "duty": Edge((origin+duty) % 1., period)},
                              {"v": "Load.v"})
                ft = np.array([0., .017, .4999, ratio*(1+1e-5), .9997, 2.37])
                orders = [-7, -2, 0, 1, 5]
                direct = m.sidebands(ft/period, orders)
                for k, measured in m.sidebands(ft/period, orders, method="balance").items():
                    s = 2j*np.pi*(ft+k)/period
                    g = (1+s*esr*cap)/(1+s*(ind/load+esr*cap)+s*s*ind*cap*(1+esr/load))
                    p = duty*np.sinc(k*duty)*np.exp(-2j*np.pi*k*(origin+duty/2))
                    edge = np.exp(-2j*np.pi*k*(origin+duty))
                    reference = np.column_stack([g*p, g*edge])
                    got = measured[:, 0]/[1., 5.]
                    ordinary = direct[k][:, 0]/[1., 5.]
                    null = k != 0 and k*duty == round(k*duty)
                    if null:
                        null_error = finite_max(null_error, finite_max(abs(got[:, 0])), finite_max(abs(ordinary[:, 0])))
                    cols = [1] if null else [0, 1]
                    residual = abs(got[:, cols]/reference[:, cols]-1)
                    integral_errors.extend(abs(ordinary[:, cols]/reference[:, cols]-1).ravel().tolist())
                    pairwise.extend((abs(got[:, cols]-ordinary[:, cols])/abs(reference[:, cols])).ravel().tolist())
                    # A weak line extracted from an O(Q) waveform has an absolute integration
                    # floor from cancellation. Balance reconstructs it before that cancellation.
                    assert np.all(abs(ordinary-reference) <= 1e-9*abs(reference)+64*np.finfo(float).eps*max(1., quality))
                    total += got.size
                    errors.extend(residual.ravel().tolist())
                    if residual.max() > largest:
                        row, col = np.unravel_index(np.argmax(residual), residual.shape)
                        largest = residual[row, col]
                        where = f"worst f/fs={ft[row]:g}, k={k}, Q={quality:g}, fr/fs={ratio:g}, D={duty:g}, column={cols[col]}"
                cases += 1
    assert null_error < 2e-13, null_error
    return finite_max(errors), 1e-9, (
        f"{cases} points, {total} gains, p99={np.percentile(errors,99):.3g}, "
        f"default max/p99={finite_max(integral_errors):.3g}/{np.percentile(integral_errors,99):.3g}, "
        f"method difference median/p99/max={np.median(pairwise):.3g}/{np.percentile(pairwise,99):.3g}/{finite_max(pairwise):.3g}, "
        f"exact-null absolute={null_error:.3g} V/V, {where}")


def test_current_mode_grid():
    """At every duty the two current plateaus have exact transform
    beta exp(-jk2piD) exp(j pi v) sinc(v)/(z-lambda), v=fT+k. The sinc
    form includes the removable DC image when the injection is a clock harmonic."""
    errors = []
    stable = unstable = 0
    for duty in (.21, .34, .43, .492, .509, .61, .72, .78):
        for slope in (0., 4.2e4, 1.3e5):
            sim, x = current_mode(duty, slope)
            orbit = sim.steady_state(orbit="any", x0=x, n_init=0, nsamp=2, tol=1e-10)
            a = floquet(orbit)
            if a.status == "stable":
                stable += 1
            else:
                unstable += 1
            model = linearize(orbit, {"r": Threshold("peak")}, {"i": "L.i"})
            ft = np.array([0., .04, .41, .499, .5, 1., 1.47])
            beta = (12/18e-6)/(12*(1-duty)/18e-6+slope)
            lam = 1-beta
            assert a.status == ("stable" if abs(lam) < 1 else "unstable")
            z = np.exp(2j*np.pi*ft)
            for k, h in model.sidebands(ft/sim.T, [-2, -1, 0, 1, 3]).items():
                expected = beta*np.exp(-2j*np.pi*k*duty)*np.exp(1j*np.pi*(ft+k))*np.sinc(ft+k)/(z-lam)
                errors.extend((abs(h[:, 0, 0]-expected)/np.maximum(1., abs(expected))).tolist())
    return finite_max(errors), 1e-9, f"{stable} stable, {unstable} unstable, {len(errors)} gains, p99={np.percentile(errors,99):.3g}"


if __name__ == "__main__":
    raise SystemExit(bool(run(globals())))
