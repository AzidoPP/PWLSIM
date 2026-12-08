"""Measurement, FFT, and plan runner example."""

import numpy as np

from pwlx.analysis import (average, duty, fft, frequency, measure, monte_carlo,
                           multi_step, parse_plan, run_plan, thd)


def main():
    t = np.linspace(0.0, 1.0, 2001)
    y = 2.0 + np.sin(2*np.pi*20*t) + 0.1*np.sin(2*np.pi*40*t)
    wave = (t, y)
    f, spectrum = fft(wave, window="hann")
    print("average", average(wave), "frequency", frequency(wave, threshold=2.0))
    print("duty", duty((t, y > 2.0), threshold=.5), "thd", thd((t, y-2.0), fundamental=20.0))
    print("measure map", measure(wave, {"mean": "average", "ripple": "peak_to_peak"}))
    print("spectrum bins", f[np.argsort(abs(spectrum))[-3:]])
    print("plan tests", len(parse_plan("test|transient|average|{\\\"min\\\": 0}")))


if __name__ == "__main__":
    main()
