"""Physical targets and separately specified fingerprints of known failures."""
from dataclasses import dataclass
import math
import re


@dataclass(frozen=True)
class Values:
    numbers: tuple
    tolerances: tuple

    def __post_init__(self):
        if not self.numbers or len(self.numbers) != len(self.tolerances):
            raise ValueError("one absolute tolerance is required for each witness quantity")
        if any(t < 0 or not math.isfinite(t) for t in self.tolerances):
            raise ValueError("witness tolerances must be finite and nonnegative")

    def matches(self, actual):
        return (isinstance(actual, tuple) and len(actual) == len(self.numbers)
                and all(math.isfinite(v) and abs(v-e) <= a
                        for v, e, a in zip(actual, self.numbers, self.tolerances)))

    def describe(self):
        return ", ".join(f"{v:.12g} ± {t:.2g}" for v,t in zip(self.numbers,self.tolerances))


def values(number, tolerance):
    if isinstance(number, (float, int)):
        return Values((number,), (tolerance,))
    return Values(tuple(number), tuple(tolerance))


@dataclass(frozen=True)
class Failure:
    name: str
    message: str


@dataclass(frozen=True)
class Error:
    names: tuple
    tokens: tuple
    pattern: str = ""
    time: tuple = ()

    def matches(self, actual):
        signature = (isinstance(actual, Failure) and actual.name in self.names
                and all(token.lower() in actual.message.lower() for token in self.tokens)
                and re.search(self.pattern, actual.message, re.IGNORECASE) is not None)
        if not signature or not self.time:
            return signature
        match = re.search(r"\bt\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",actual.message)
        return match is not None and abs(float(match[1])-self.time[0]) <= self.time[1]

    def describe(self):
        return " ".join(filter(None, ("/".join(self.names), ", ".join(self.tokens), self.pattern)))


@dataclass(frozen=True)
class Witness:
    name: str
    mechanism: str
    quantity: str
    run: object
    expected: object
    defect: object

    def evaluate(self, engine):
        try:
            result = self.run(engine)
            actual = tuple(float(v) for v in result) if isinstance(result, (tuple,list)) else (float(result),)
        except Exception as exc:
            actual = Failure(type(exc).__name__, str(exc))
        if self.expected.matches(actual):
            status = "FIXED"
        elif self.defect.matches(actual):
            status = "DEFECT"
        else:
            status = "OTHER"
        display = (actual.name + ": " + actual.message if isinstance(actual, Failure)
                   else ", ".join(f"{v:.12g}" for v in actual))
        return status, display
