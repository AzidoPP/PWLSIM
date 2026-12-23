"""Import the text deck dialect accepted by the SIMPLIS standalone solver.

The importer deliberately targets the linear and piecewise-linear cards emitted
by :func:`write_simplis`.  SIMPLIS auxiliary cards are ignored when they carry
no user circuit state.  Unsupported behavioural models raise in strict mode.
"""
from __future__ import annotations

import math
import re
import warnings

from .elaborate import elaborate
from .parser import parse
from .syntax import NetlistSyntaxError, Position


_SUFFIX = {"f": -15, "p": -12, "n": -9, "u": -6, "m": -3,
           "k": 3, "meg": 6, "g": 9, "t": 12}


def simplis_number(text: str, *, infinite: bool = False) -> float:
    """Number of a SIMPLIS deck or SIMetrix schematic field, with one optional engineering suffix.

    Any other tail (a unit) is a ValueError; ``infinite=True`` also accepts ``inf`` (a resistance).
    """
    value = text.strip().rstrip(",")
    if value.startswith("="):
        value = value[1:]
    if infinite and value.lower() in ("inf", "+inf"):
        return math.inf
    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)([A-Za-z]+)?", value)
    if not match or (match[2] and match[2].lower() not in _SUFFIX):
        raise ValueError(value)
    mantissa, suffix = match.groups()
    scale = 1.0 if not suffix else 10.0 ** _SUFFIX[suffix.lower()]
    result = float(mantissa) * scale
    if not math.isfinite(result):
        raise ValueError(value)
    return result


def _field(token: str) -> str:
    return token.split("=", 1)[1] if "=" in token else token


def _fields(tokens):
    return {k.upper(): _field(v) for k, v in (t.split("=", 1) for t in tokens if "=" in t)}


def _fmt(value: float) -> str:
    return repr(float(value))


def _vpwlr(fields):
    """Decompose a continuous two-segment rectifying law into linear and unilateral terms."""
    if simplis_number(fields['NSEG']) != 2:
        return None
    v0, knee, v2 = (simplis_number(fields[f'X{k}']) for k in range(3))
    i0, i1, i2 = (simplis_number(fields[f'Y{k}']) for k in range(3))
    if not v0 < knee < v2:
        raise ValueError("VPWLR breakpoints must be strictly ordered")
    off = (i1 - i0) / (knee - v0)
    on = (i2 - i1) / (v2 - knee)
    if not math.isfinite(off) or not math.isfinite(on):
        raise ValueError("VPWLR slopes must be finite")
    if not 0.0 <= off < on:
        return None
    return knee, off, i1 - off * knee, 1.0 / (on - off)


def _pairs(fields, prefix="X"):
    pairs = []
    for key in fields:
        if key.upper().startswith(prefix):
            try:
                i = int(key[len(prefix):])
            except ValueError:
                continue
            ykey = "Y" + str(i)
            if ykey in fields:
                pairs.append((i, simplis_number(fields[key]), simplis_number(fields[ykey])))
    pairs.sort()
    if len(pairs) < 2:
        raise ValueError("PWL requires at least two points")
    return " ".join(f"{_fmt(t)} {_fmt(y)}" for _, t, y in pairs)


def _logical_lines(text):
    pending = ""
    start = 0
    for line_no, raw in enumerate(text.removeprefix("\ufeff").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith(("*", ";", "$")):
            continue
        if line.startswith("+"):
            if not pending:
                raise NetlistSyntaxError(Position("<string>", line_no, 1), "continuation without a card")
            pending += " " + line[1:].strip()
            continue
        if pending:
            yield start, pending
        pending, start = line, line_no
    if pending:
        yield start, pending


def read_simplis(text, filename="<string>", *, strict=False):
    """Parse a SIMPLIS deck into an elaborated :class:`~pwlx.netlist.deck.Deck`.

    ``strict=True`` raises on the first unsupported card.  In the default mode
    vendor display, print and auxiliary POP cards are skipped; element cards that
    cannot be imported (X, B, T, ...) and the bodies of .SUBCKT definitions are left
    out and listed in a UserWarning.
    """
    node_map = {"0": "0", "gnd": "0"}
    model_lines = []
    cards = []
    params = []
    analysis = None
    period = None
    pop = False
    pul_period = None
    unsupported = []
    rectifiers = {}

    def node(token):
        return node_map.get(token.lower(), token)

    def fail(line_no, message):
        raise NetlistSyntaxError(Position(filename, line_no, 1), message)

    logical = list(_logical_lines(text))
    occupied = {line.split()[0].lower() for _, line in logical}
    occupied.update(line.split()[1].lower() for _, line in logical
                    if line.upper().startswith(".MODEL ") and len(line.split()) > 1)

    def allocate(prefix):
        name = prefix
        i = 0
        while name.lower() in occupied:
            i += 1
            name = f"{prefix}_{i}"
        occupied.add(name.lower())
        return name

    # Node aliases are declared before devices by the writer.  Accept maps in
    # either order so hand-authored decks work too.
    for line_no, line in logical:
        tok = line.split()
        if tok and tok[0].upper() == ".NODE_MAP" and len(tok) >= 3:
            node_map[tok[2]] = tok[1]
            node_map[tok[2].lower()] = tok[1]
        if len(tok) >= 3 and tok[0].upper() == ".MODEL" and tok[2].upper() == "VPWLR":
            try:
                rectifiers[tok[1].lower()] = _vpwlr(_fields(tok[3:]))
            except (KeyError, ValueError) as error:
                fail(line_no, f"invalid .MODEL {tok[1]} VPWLR: {error}")

    dropped = []          # element cards and subcircuit bodies not imported (reported, never silent)
    subcircuit = None
    for line_no, line in logical:
        tok = line.split()
        if not tok:
            continue
        head = tok[0]
        upper = head.upper()
        if subcircuit is not None:
            # a .SUBCKT body is not a top-level network: importing its cards would connect the
            # subcircuit's local node names to the global ones
            if upper == ".ENDS":
                subcircuit = None
            elif not upper.startswith("."):
                dropped.append((line_no, f"{head} (in .SUBCKT {subcircuit})"))
            continue
        if upper == ".SUBCKT":
            subcircuit = tok[1] if len(tok) > 1 else "?"
            unsupported.append((line_no, head))
            continue
        if upper == ".NODE_MAP" or upper in (".PRINT", ".OPTIONS", ".END"):
            continue
        if upper == ".PARAM":
            for item in tok[1:]:
                if "=" in item:
                    key, value = item.split("=", 1)
                    try:
                        params.append(f"{key.lower()}={_fmt(simplis_number(value))}")
                    except ValueError:
                        if strict:
                            fail(line_no, f"invalid .PARAM value {item!r}")
            continue
        if upper == ".TRAN":
            vals = [x for x in tok[1:] if "=" not in x]
            try:
                nums = [simplis_number(x) for x in vals]
            except ValueError:
                fail(line_no, "invalid .TRAN values")
            if not 1 <= len(nums) <= 2 or nums[0] <= 0 or (len(nums) == 2 and not 0 <= nums[1] < nums[0]):
                fail(line_no, ".TRAN expects tstop > 0 and 0 <= tsave < tstop")
            analysis = f".tran {_fmt(nums[0])}"
            continue
        if upper == ".AC":
            if len(tok) < 3:
                fail(line_no, "invalid .AC card")
            mode = tok[1].lower()
            try:
                vals = [simplis_number(x) for x in tok[2:]]
            except ValueError:
                fail(line_no, "invalid .AC values")
            if mode == "lin" and len(vals) >= 3:
                vals[0] += 1.0  # SIMPLIS specifies intervals, netlist uses points.
            analysis = ".ac " + mode + " " + " ".join(_fmt(x) for x in vals)
            continue
        if upper == ".POP":
            pop = True
            continue
        if upper == ".MODEL":
            if len(tok) < 3:
                fail(line_no, "invalid .MODEL card")
            name, family = tok[1], tok[2].upper()
            vals = _fields(tok[3:])
            try:
                if family in ("SW", "VCSW"):
                    ron, roff = simplis_number(vals["RON"]), simplis_number(vals["ROFF"])
                    vt = simplis_number(vals.get("VT", vals.get("TH", "0")))
                    vh = simplis_number(vals.get("VH", vals.get("HYSTWD", "0")))
                    if family == "VCSW":
                        vh *= 0.5
                    init = vals.get("IC", vals.get("INIT", "0"))
                    ini = 1 if str(init).upper() in ("CLOSE", "ON", "1") else 0
                    model_lines.append(f".model {name} SW(ron={_fmt(ron)} roff={_fmt(roff)} vt={_fmt(vt)} vh={_fmt(vh)} init={ini})")
                elif family == "ICSW":
                    ron, roff = simplis_number(vals["RON"]), simplis_number(vals["ROFF"])
                    it = simplis_number(vals.get("IT", vals.get("TH", "0")))
                    ih = 0.5 * simplis_number(vals.get("HYSTWD", vals.get("IH", "0")))
                    model_lines.append(f".model {name} CSW(ron={_fmt(ron)} roff={_fmt(roff)} it={_fmt(it)} ih={_fmt(ih)})")
                elif family == "D":
                    vf = simplis_number(vals.get("VF", vals.get("Vf", "0")))
                    ron = simplis_number(vals.get("RON", "0"))
                    roff = simplis_number(vals.get("ROFF", "inf"), infinite=True)
                    extra = f" tau={_fmt(simplis_number(vals['TAU']))}" if "TAU" in vals else ""
                    model_lines.append(f".model {name} D(vf={_fmt(vf)} ron={_fmt(ron)} roff={_fmt(roff)}{extra})")
                elif family == "VPWLR" and rectifiers[name.lower()] is not None:
                    continue
                else:
                    unsupported.append((line_no, f".MODEL {name} {family}"))
            except (KeyError, ValueError):
                fail(line_no, f"invalid .MODEL {name}")
            continue
        if upper.startswith("."):
            if strict:
                unsupported.append((line_no, head))
            continue
        if upper.startswith("!"):
            if upper.startswith("!R") and len(tok) >= 4:
                rectifier = rectifiers.get(tok[3].lower())
                if rectifier is not None:
                    knee, conductance, offset, resistance = rectifier
                    terminals = f"{node(tok[1])} {node(tok[2])}"
                    suffix = re.sub(r"[^a-z0-9_]", "_", upper[2:].lower())
                    diode = allocate(f"d_sim_{suffix}")
                    model = allocate(f"m_sim_{suffix}")
                    model_lines.append(f".model {model} D(vf={_fmt(knee)} ron={_fmt(resistance)} roff=inf)")
                    cards.append(f"{diode} {terminals} {model}")
                    if conductance:
                        cards.append(f"{allocate(f'r_sim_{suffix}')} {terminals} {_fmt(1.0 / conductance)}")
                    if offset:
                        cards.append(f"{allocate(f'i_sim_{suffix}')} {terminals} {_fmt(offset)}")
                    continue
            # Bridge auxiliaries such as !DPOPTRIG and !R_shape are generated
            # implementation details.  Their physical primitive is represented
            # by the user card that follows them.
            if strict:
                unsupported.append((line_no, head))
            continue
        kind = upper[0]
        try:
            if kind in "RLC" and len(tok) >= 4:
                name, n1, n2 = head, node(tok[1]), node(tok[2])
                value = simplis_number(tok[3])
                ic = _fields(tok[4:]).get("IC")
                tail = f" IC={_fmt(simplis_number(ic))}" if ic is not None else ""
                cards.append(f"{kind.lower()}{name[1:]} {n1} {n2} {_fmt(value)}{tail}")
            elif kind in "VI" and len(tok) >= 4:
                name, n1, n2 = head, node(tok[1]), node(tok[2])
                form = tok[3].upper()
                if form == "DC":
                    dc = simplis_number(tok[4])
                    ac_at = next((i for i, value in enumerate(tok[5:], 5) if value.upper() == "AC"), None)
                    if ac_at is None:
                        cards.append(f"{kind.lower()}{name[1:]} {n1} {n2} {_fmt(dc)}")
                    else:
                        amp = simplis_number(tok[ac_at + 1])
                        phase = simplis_number(tok[ac_at + 2]) if len(tok) > ac_at + 2 else 0.0
                        cards.append(f"{kind.lower()}{name[1:]} {n1} {n2} {_fmt(dc)} AC {_fmt(amp)} {_fmt(phase)}")
                elif form == "AC":
                    amp = simplis_number(tok[4])
                    phase = simplis_number(tok[5]) if len(tok) > 5 else 0.0
                    cards.append(f"{kind.lower()}{name[1:]} {n1} {n2} AC {_fmt(amp)} {_fmt(phase)}")
                elif form == "PWL":
                    fields = _fields(tok[4:])
                    cards.append(f"{kind.lower()}{name[1:]} {n1} {n2} PWL({_pairs(fields)})")
                elif form == "PUL":
                    fields = _fields(tok[4:])
                    low, high = simplis_number(fields.get("V1", "0")), simplis_number(fields.get("V2", "0"))
                    freq = simplis_number(fields.get("FREQ", "1"))
                    ratio = simplis_number(fields.get("DRATIO", "0.5"))
                    delay = simplis_number(fields.get("DELAY", "0"))
                    T = 1.0 / freq
                    pul_period = T
                    cards.append(f"{kind.lower()}{name[1:]} {n1} {n2} PULSE({_fmt(low)} {_fmt(high)} {_fmt(delay)} 0 0 {_fmt(ratio*T)} {_fmt(T)})")
                elif form in ("SIN", "COS"):
                    fields = _fields(tok[4:])
                    off = simplis_number(fields.get("VOFFSET", "0"))
                    amp = simplis_number(fields.get("APEAK", "0"))
                    freq = simplis_number(fields.get("FREQ", "1"))
                    if freq <= 0.0 or ("TDELAY" in fields and "PDELAY" in fields):
                        fail(line_no, "SIN/COS needs positive FREQ and a single delay")
                    if "PDELAY" in fields:
                        shift = simplis_number(fields["PDELAY"])
                        delay = shift / (360.0 * freq)
                    else:
                        delay = simplis_number(fields.get("TDELAY", "0"))
                        shift = 360.0 * freq * delay
                    damp = simplis_number(fields.get("DAMP_COEF", "0"))
                    phase = 90.0 if form == "COS" else 0.0
                    if fields.get("OFF_UNTIL_DELAY", "NO").upper() == "NO" or delay <= 0.0:
                        phase -= shift
                        amp *= math.exp(damp * delay)
                        delay = 0.0
                    elif form == "COS" and strict:
                        fail(line_no, "a delayed COS held at its offset needs an explicit initial step")
                    cards.append(f"{kind.lower()}{name[1:]} {n1} {n2} SIN({_fmt(off)} {_fmt(amp)} {_fmt(freq)} {_fmt(delay)} {_fmt(damp)} {_fmt(phase)})")
                else:
                    # A bare SIMPLIS source value is accepted as DC.
                    cards.append(f"{kind.lower()}{name[1:]} {n1} {n2} {_fmt(simplis_number(tok[3]))}")
            elif kind in "EG" and len(tok) >= 6:
                cards.append(f"{kind.lower()}{head[1:]} {node(tok[1])} {node(tok[2])} {node(tok[3])} {node(tok[4])} {_fmt(simplis_number(tok[5]))}")
            elif kind in "FH" and len(tok) >= 5:
                cards.append(f"{kind.lower()}{head[1:]} {node(tok[1])} {node(tok[2])} {tok[3]} {_fmt(simplis_number(tok[4]))}")
            elif kind == "S" and len(tok) >= 6:
                name, n1, n2 = head, node(tok[1]), node(tok[2])
                if len(tok) >= 7:
                    cards.append(f"s{name[1:]} {n1} {n2} {node(tok[3])} {node(tok[4])} {tok[5]}")
                else:
                    cards.append(f"s{name[1:]} {n1} {n2} {node(tok[3])} {tok[4]}")
            elif kind == "W" and len(tok) >= 5:
                cards.append(f"w{head[1:]} {node(tok[1])} {node(tok[2])} {tok[3]} {tok[4]}")
            elif kind == "D" and len(tok) >= 4:
                cards.append(f"d{head[1:]} {node(tok[1])} {node(tok[2])} {tok[3]}")
            elif kind == "K" and len(tok) >= 4:
                cards.append(f"k{head[1:]} {tok[1]} {tok[2]} {_fmt(simplis_number(tok[3]))}")
            else:
                unsupported.append((line_no, head))
                dropped.append((line_no, head))
        except (KeyError, ValueError):
            fail(line_no, f"cannot import SIMPLIS card {line!r}")

    if pop and analysis is None:
        if pul_period is None:
            if strict:
                fail(1, ".POP has no recoverable period")
        else:
            period = pul_period
            analysis = ".steady"
    elif pop and analysis is not None and analysis.startswith(".tran"):
        # A deck may contain both POP setup and a post-POP transient.  The
        # canonical representation retains the transient as the requested run.
        pass
    if period is None and pop and pul_period is not None:
        period = pul_period
    if unsupported and strict:
        line_no, card = unsupported[0]
        fail(line_no, f"unsupported SIMPLIS card {card}")
    if dropped:
        listed = ", ".join(f"{card} (line {n})" for n, card in dropped[:20])
        more = f" and {len(dropped) - 20} more" if len(dropped) > 20 else ""
        warnings.warn(f"read_simplis({filename}): {len(dropped)} element card(s) not imported: {listed}{more}",
                      stacklevel=2)
    if not cards:
        fail(1, "SIMPLIS deck contains no importable physical elements")
    title = str(filename).replace('\\', '/').replace('"', "'")
    lines = [f'.title "{title}"', *params, *model_lines, *cards]
    if period is not None:
        lines.append(f".period {_fmt(period)}")
    if analysis is not None:
        lines.append(analysis)
    lines.append(".end")
    canonical = "\n".join(lines) + "\n"
    try:
        return elaborate(parse(canonical, filename))
    except NetlistSyntaxError:
        raise


parse_simplis = read_simplis

__all__ = ["read_simplis", "parse_simplis", "simplis_number"]
