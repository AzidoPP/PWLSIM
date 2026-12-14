"""Small-signal deck paths against the circuit equations of the sampled buck and mode blocks."""
import numpy as np

from pwlsim._cpp_backend import resolve_backend
from tests.xval import sampled_loop, mode_blocks
from . import test_digital_buck as buck
from . import test_mode_blocks as blocks


def test_sampled_loop_deck():
    _, result = sampled_loop.engine(resolve_backend())
    ref = buck.model(sampled_loop.frequencies())
    error = np.array([result["analog"] / ref["measured"] - 1., result["digital"] / ref["L"] - 1.])
    return np.max(abs(error)), 1e-12


def test_mode_block_decks():
    # Unloaded divider of the two finite switches, driven by a unit source.
    hi, lo = 1e9 / (1e9 + 1e-3), 1e-3 / (1e9 + 1e-3)
    rate = blocks.rate_loop_closed(hi, lo)["pieces"]("vr")
    _, record = blocks.pi_closed(hi, lo)
    errors = []
    for case, pieces in (("rate", rate), ("pi", blocks.pi_pieces(record, "vr"))):
        ref = np.array([blocks.reference_harmonics(pieces, blocks.T, f, (0,))[0][0] for f in mode_blocks.FREQS])
        if case == "rate":
            ref *= hi
        errors.extend(abs(mode_blocks.engine(case) / ref - 1.))
    return np.max(errors), blocks.CLOSED_FORM_RTOL


def test_mode_block_record():
    # A carrier and a translated sideband have zero projection at each injected tone.
    span = mode_blocks.RECORD * mode_blocks.T
    t = np.linspace(0., 2*span, 4097)
    f = mode_blocks.FREQS[1]
    y = np.sin(2*np.pi*f*t) + np.cos(2*np.pi*t/mode_blocks.T) + np.cos(2*np.pi*(1/mode_blocks.T-f)*t)
    measured = mode_blocks.record_tones(t, y, span)
    try:
        mode_blocks.record_tones(t[:-1], y[:-1], span)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete record accepted")
    return np.max(abs(measured - np.array([0., -1j, 0.]))), 1e-12
