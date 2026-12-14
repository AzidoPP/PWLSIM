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
