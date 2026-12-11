# Working on pwlsim

- `main` is the released engine, `next` is development; both are public. Other branches are working branches and stay
  local until they are merged into `next`.
- A change is merged into `next` when every suite of `README.md` ("Tests and gates") passes on both backends as it did
  before, the benchmark gate keeps its counts and no case is slower beyond scatter (`python -B -m tools.bench pair`),
  and Python and C++ give the same discrete outcomes and values equal to round-off.
- A wrong result is fixed at its cause. Guards, iteration caps, widened tolerances and fitted factors are not fixes.
  Decisions use no absolute constants: the same verdicts when time or units are rescaled.
- A reference for a test is independent of the engine: a closed form, a high-precision solve, or another simulator —
  not the engine at other settings.
- `STATUS.md` holds one row per open item: a defect found and not fixed in the same change gets a row, a closed item
  loses its row. `tests/repro/` holds reproducers of open items.
- Documents and code comments describe the current state. History lives in Git.
- Commit messages and files describe the engine only: nothing about the machine, the people or the projects it is
  used in. History of `main` and `next` is not rewritten.
- No code or text copied from other simulators or their manuals; their ideas may be used.
