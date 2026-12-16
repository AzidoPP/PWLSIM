# Working on pwlsim

- `main` is the released engine, `next` is development; both are public. Other branches are working branches and stay
  local until they are merged into `next`.
- A change is merged into `next` when every suite of `README.md` ("Tests and gates") passes on both backends as it did
  before, the benchmark gate passes (`python -B -m tools.bench gate`), no case is slower beyond scatter
  (`python -B -m tools.bench pair`), and Python and C++ give the same discrete outcomes and values that agree within
  the bars of `tests/support/bars.py`.
- A wrong result is fixed at its cause. Guards, iteration caps, widened tolerances and fitted factors are not fixes.
  Decisions use no absolute constants: the same verdicts when time or units are rescaled.
- A reference for a test is independent of the engine: a closed form, a high-precision solve, or another simulator —
  not the engine at other settings.
- A numerical result is accepted against a closed form first; otherwise inside the spread of SIMPLIS, PLECS and
  ngspice, each with its own error bar. The engine is not fitted to one tool.
- The engine is general: nothing specific to one converter or one user. A new element follows the existing
  extension pattern (element, stamp, netlist card, tool writers, tests, reference entry).
- The built C++ core in `src/pwlsim/_native/` is not rebuilt automatically: rebuild after every change under
  `cpp/`, or the C++ backend runs old code.
- `STATUS.md` holds one row per open item: a defect found and not fixed in the same change gets a row, a closed item
  loses its row. `tests/repro/` holds reproducers of open items.
- Documents and code comments describe the current state. History lives in Git.
- Commit messages and files describe the engine only: nothing about the machine, the people or the projects it is
  used in. History of `main` and `next` is not rewritten.
- No code or text copied from other simulators or their manuals; their ideas may be used.
