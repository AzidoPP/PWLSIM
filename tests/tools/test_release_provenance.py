"""Release provenance checks for package/backend/options identity, and the switches a user library registers.

usage: python -B -m tests.tools.test_release_provenance"""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

from pwlsim.provenance import execution_stamp, register_stamp_switch, stamp_switches

from tests.support.paths import REPO


def _options(stamp):
    return json.loads(stamp.split(":", 2)[2])["options"]


def run():
    saved = {name: os.environ.get(name) for name in (
        "PWLSIM_STORAGE", "PWLSIM_CANONICAL_PEAKS", "PWLSIM_EVENT_SEARCH",
        "PWLSIM_BLOCKS", "PWLSIM_TEST_USER_SWITCH",
    )}
    try:
        options = SimpleNamespace(
            lazy_powers=False, canonical_peaks=False, event_search=None,
            block_dynamics=False, lazy_recording=False, track_gate_edits=False,
        )
        pure = execution_stamp(options=options, backend='python')
        compiled = execution_stamp(options=options, backend='cpp')
        assert pure != compiled and '"core"' in compiled and '"core"' not in pure
        options.lazy_powers = True
        lazy = execution_stamp(options=options, backend='python')
        assert pure != lazy
        assert lazy == execution_stamp(options=options, backend='python')
        for name in saved:
            os.environ.pop(name, None)
        script = "from pwlsim.provenance import execution_stamp; print(execution_stamp())"
        first = subprocess.check_output([sys.executable, "-B", "-c", script], cwd=REPO, text=True).strip()
        second = subprocess.check_output([sys.executable, "-B", "-c", script], cwd=REPO, text=True).strip()
        assert first == second
        print("PASS provenance identity: backend, option and repeated-process checks")

        # a user library's switch: stated in every stamp once registered (option attribute, else environment)
        engine = {name for name, _, _ in stamp_switches()}
        assert 'user_switch' not in _options(execution_stamp(options=options, backend='python'))
        register_stamp_switch('user_switch', 'PWLSIM_TEST_USER_SWITCH')
        register_stamp_switch('user_switch', 'PWLSIM_TEST_USER_SWITCH')          # the same definition again
        assert _options(execution_stamp(options=options, backend='python'))['user_switch'] == 'off'
        os.environ['PWLSIM_TEST_USER_SWITCH'] = '1'
        assert _options(execution_stamp(options=options, backend='python'))['user_switch'] == '1'
        options.user_switch = True
        assert _options(execution_stamp(options=options, backend='python'))['user_switch'] == 'on'
        for name, environment in (('user_switch', 'OTHER_VARIABLE'), ('lazy_powers', 'OTHER_VARIABLE')):
            try:
                register_stamp_switch(name, environment)
            except ValueError:
                pass
            else:
                raise AssertionError('a second definition of %r was accepted' % name)
        assert {name for name, _, _ in stamp_switches()} == engine | {'user_switch'}
        print("PASS registered stamp switch: off by default, environment and option values, conflicting definitions refused")
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


if __name__ == "__main__":
    run()
