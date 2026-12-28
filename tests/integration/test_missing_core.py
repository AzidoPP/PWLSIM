"""The package without the C++ core (PWLSIM_CORE_LIB naming no file): circuits, netlists and simulators are built, and the first
call that needs the core raises an error that names the file and the build command.

    python -B -m tests.integration.test_missing_core"""
import json
import os
import subprocess
import sys

from tests.support.paths import REPO, TMP

CHILD = r"""
import json
import pwlsim as P
from pwlx import netlist
c = P.Circuit('rc')
c.V('V', 'a', '0', 1.0); c.R('R', 'a', 'b', 1e3); c.C('C', 'b', '0', 1e-6)
deck = netlist.parse('* rc\nV1 a 0 1\nR1 a b 1k\nC1 b 0 1u\n.tran 1m\n.end\n')
sim = P.Simulator(c, 1e-3, {}, precision='required')
out = dict(available=P.cpp_available(), states=list(sim.state_names), deck=type(deck).__name__)
for name, call in dict(transient=lambda: sim.transient(1e-3), configuration=lambda: sim.configuration(())).items():
    try:
        call()
    except FileNotFoundError as e:
        out[name] = str(e)
print(json.dumps(out))
"""


def main():
    missing = str(TMP / 'no_such_core.dll')
    done = subprocess.run([sys.executable, '-B', '-c', CHILD], env=dict(os.environ, PWLSIM_CORE_LIB=missing), cwd=REPO,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-1500:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out['available'] is False and out['states'] == ['C.v'], out
    for call in ('transient', 'configuration'):
        assert missing in out[call] and 'build.ps1' in out[call] and 'build.sh' in out[call], out
    print('PASS without the core circuits, netlists and simulators are built; a run names the file and the build command')


if __name__ == '__main__':
    main()
