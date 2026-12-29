"""Cards of a SIMPLIS deck.

Both writers (pwlx.simplis_bridge from a Circuit, pwlx.netlist.simplis from a deck) fill one DeckBuilder: it holds the
cards, gives every device, model and node its name or number, and makes the text once at the end.  A card is a tuple
of texts, the device name first; ``add`` turns numbers into the tool's form and refuses what the tool cannot take, so
a refusal comes where the card is written.
"""
import hashlib
import math
import re

SMALLEST, LARGEST = 1e-99, 1e100     # magnitudes the tool reads: exponents of at most two digits
LINE_MAX = 150                       # the tool takes lines of 160 characters
FIELD_MAX = 80
NAME_MAX = 60
R_MIN_DEFAULT = 1e-6                 # written for r_on = 0 (SIMPLIS needs RON / slopes > 0)
R_MAX_DEFAULT = 1e12                 # written for r_off = inf


class SimplisError(Exception):
    """base class of the SIMPLIS layer's errors"""


class ExportError(SimplisError):
    """a circuit, schedule or value that cannot be translated"""


def fnum(x):
    """SIMPLIS floating-point entry: shortest round-trip repr, exponent of at most two digits, no leading '+'."""
    x = float(x)
    if not math.isfinite(x):
        raise ExportError("non-finite number %r cannot be written to a SIMPLIS deck" % x)
    if x == 0.0:
        return "0"
    if abs(x) < SMALLEST:
        raise ExportError("nonzero value %r is below SIMPLIS's numeric range (exponent > 2 digits)" % x)
    if abs(x) >= LARGEST:
        raise ExportError("number %r too large for a SIMPLIS deck (exponent > 2 digits)" % x)
    s = repr(x)
    if "e" in s:
        m, e = s.split("e")
        if m.endswith(".0"):
            m = m[:-2]
        s = "%se%s%02d" % (m, "-" if int(e) < 0 else "+", abs(int(e)))
    elif s.endswith(".0"):
        s = s[:-2]
    return s


def _field(value):
    text = fnum(value) if isinstance(value, float) else str(value)
    if len(text) > FIELD_MAX:
        raise ExportError("SIMPLIS field longer than %d characters: %r" % (FIELD_MAX, text))
    return text


def _card(fields, params):
    return (*map(_field, fields), *("%s=%s" % (k, _field(v)) for k, v in params.items()))


def _lines(card):
    """the text lines of a card, '+' starting a continuation line"""
    out = [card[0]]
    for field in card[1:]:
        if len(out[-1]) + 1 + len(field) > LINE_MAX:
            out.append("+")
        out[-1] += " " + field
    return out


def hysteresis_width(width, threshold):
    """HYSTWD of a comparison: SIMPLIS needs it positive, so no hysteresis is 1e-9 of the threshold (of 1 at least)"""
    return width or 1e-9 * max(1.0, abs(threshold))


def table(points):
    """the NSEG, X0, Y0, X1 ... parameters of a piecewise-linear curve"""
    out = {"NSEG": len(points) - 1}
    for j, (x, y) in enumerate(points):
        out["X%d" % j], out["Y%d" % j] = float(x), float(y)
    return out


def sanitize(name):
    return re.sub(r"[^A-Za-z0-9_]", "_", str(name)) or "x"


def _allocate(name, used):
    """name (a long one shortened, with a digest) or, if it is taken, name_2, name_3 ...; the tool's names differ in
    more than case"""
    if len(name) > NAME_MAX:
        name = name[:48] + "_" + hashlib.sha256(name.encode()).hexdigest()[:8]
    out, k = name, 1
    while out.lower() in used:
        k += 1
        out = "%s_%d" % (name, k)
    used.add(out.lower())
    return out


class DeckBuilder:
    """the cards of one deck.  circuit_nodes: the names of the circuit's nodes; the nodes of generated networks get
    keys apart from them.  r_min, r_max: floor of on-resistances and ceiling of off-resistances."""

    def __init__(self, title, circuit_nodes=(), r_min=R_MIN_DEFAULT, r_max=R_MAX_DEFAULT):
        self.title = "* " + title.replace("\n", " ")[:150].removeprefix("* ")
        self.header = []                    # comment lines under the title
        self.analyses = []                  # .PRINT, .OPTIONS and the analysis cards
        self.cards = []
        self.comments = []                  # comment lines at the end
        self.node_num = {"0": 0}            # node key -> number
        self.alias = {}                     # node key -> .NODE_MAP alias
        self.r_min, self.r_max = r_min, r_max
        self._circuit_nodes = set(circuit_nodes)
        self._models = {}                   # (type, parameters) -> name
        self._references = {}               # voltage -> node
        self._devices, self._model_names, self._aliases = set(), set(), set()

    # ---- nodes
    def _number(self, key, alias):
        if key not in self.node_num:
            self.node_num[key] = len(self.node_num)
            if alias is not None:
                alias = sanitize(alias)
                self.alias[key] = _allocate(alias if re.search("[A-Za-z]", alias) else "N" + alias, self._aliases)
        return self.node_num[key]

    def node(self, name):
        """number of a circuit node"""
        name = str(name)
        return 0 if name.lower() in ("0", "gnd") else self._number(name, name)

    def auxiliary(self, name, alias=None):
        """number of the node `name` of the generated networks (its key starts with '~')"""
        key = "~" + name
        while key in self._circuit_nodes:
            key = "~" + key
        return self._number(key, alias)

    def internal(self, hint):
        """number of a new node of the generated networks"""
        return self.auxiliary("%s~%d" % (hint, len(self.node_num)))

    def reference(self, volts):
        """node of the deck's one DC source of `volts` to ground"""
        volts = float(volts)
        if volts not in self._references:
            node = self._references[volts] = self.internal("ref")
            self.add(self.dev("V", "REF"), node, 0, "DC", volts)
        return self._references[volts]

    # ---- names
    def dev(self, keyword, name):
        """device name for the keyword ('R', 'V', '!C' ...) and the circuit's name: a name that starts with a
        one-letter keyword keeps it.  SIMPLIS prints the keyword part of a device name in upper case and the rest as
        written ('vin' -> I(Vin), '!rd1' -> I(!Rd1)), so the names here equal those of its output files."""
        base = sanitize(name)
        if len(keyword) == 1 and base[0].upper() == keyword and len(base) > 1:
            base = base[1:]
        return _allocate(keyword + base, self._devices)

    def model(self, kind, hint, **params):
        """name of the .MODEL of this kind and these parameters (one card however often it is asked for)"""
        params = _card((), params)
        if (kind, params) not in self._models:
            self._models[kind, params] = _allocate("M" + sanitize(hint), self._model_names)
        return self._models[kind, params]

    # ---- cards
    def add(self, name, *fields, **params):
        """one device card: name, fields, KEY=value parameters; returns the name"""
        self.cards.append(_card((name, *fields), params))
        return name

    def bounded(self, ron, roff):
        """the resistances of a switch or diode within the floor and the ceiling of the deck"""
        return max(ron, self.r_min), min(roff, self.r_max)

    def switch_model(self, hint, ron, roff, threshold, hysteresis=0.0, logic="POS", current=False):
        """model of a simple switch closed above the threshold (logic NEG: below) of a voltage, or of a current"""
        return self.model("ICSW" if current else "VCSW", hint, RON=float(ron), ROFF=float(roff), TH=float(threshold),
                          HYSTWD=hysteresis_width(hysteresis, threshold), LOGIC=logic)

    def pwl_source(self, name, plus, minus, points):
        """a V or I source that runs once through the points (t, value)"""
        if len(points) == 2:
            (t0, y0), (t1, y1) = points
            points = [points[0], (t0 + (t1 - t0) / 2, y0 + (y1 - y0) / 2), points[1]]
        if not 3 <= len(points) <= 254:
            raise ExportError("SIMPLIS PWL sources allow 2 to 253 segments")
        return self.add(name, plus, minus, "PWL", **table(points))

    def pwl_resistor(self, name, plus, minus, points, start=-math.inf):
        """a !R whose current plus -> minus is the PWL function of its voltage through the points; it starts on the
        segment that holds `start` volts"""
        segment = sum(x <= start for x, _ in points[1:-1]) + 1
        return self.add(self.dev("!R", name), plus, minus, self.model("VPWLR", name, **table(points)), IC=segment)

    def sawtooth(self, name, node, period, delay, low=0.0, high=1.0, running=True):
        """a SAW source low -> high to ground that restarts at `delay`; running: periodic in its phase before the
        delay, else low until then"""
        return self.add(name, node, 0, "SAW", V1=low, V2=high, FREQ=1 / period, DELAY=float(delay),
                        OFF_UNTIL_DELAY="NO" if running else "YES")

    def windows(self, name, node, spans, period, high):
        """0 / `high` volts on `node`: PUL sources in series to ground, one per on-interval (start, width), periodic in
        their phase (no start at t = 0)"""
        for k, (start, width) in enumerate(spans):
            back = self.internal(name) if k < len(spans) - 1 else 0
            self.add(self.dev("V", name), node, back, "PUL", V1=0, V2=float(high), FREQ=1.0 / period,
                     DRATIO=width / period, DELAY=start % period, OFF_UNTIL_DELAY="NO")
            node = back

    def analysis(self, *fields, **params):
        """one .PRINT, .OPTIONS or analysis card"""
        self.analyses.append(_card(fields, params))

    def text(self):
        maps = [(".NODE_MAP", alias, str(self.node_num[key])) for key, alias in self.alias.items()]
        models = [(".MODEL", name, kind, *params) for (kind, params), name in self._models.items()]
        body = [line for card in [*self.analyses, *maps, *self.cards, *models] for line in _lines(card)]
        return "\n".join([self.title, *self.header, *body, *self.comments, ".END", ""])
