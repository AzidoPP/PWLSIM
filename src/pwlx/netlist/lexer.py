"""Physical-line tokenizer with SPICE continuation and comment rules."""
import json
import re

from .syntax import NetlistSyntaxError, Position, Token

_WORD = re.compile(r"[a-zA-Z0-9_:.]+")
_EXP_SIGN = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[Ee][+-][0-9]+[a-zA-Z]*")
_STRING = json.JSONDecoder()


def tokenize(text, filename="<string>"):
    """Yield token tuples, one per logical card, with an end-of-line sentinel."""
    pending = []
    end = None
    for line_number, line in enumerate(text.removeprefix("\ufeff").splitlines(), 1):
        i = len(line) - len(line.lstrip())
        if i == len(line) or line[i] in "*;$":
            continue
        if line[i] == "+":
            if not pending:
                raise NetlistSyntaxError(Position(filename, line_number, i + 1),
                                         "expected a card before continuation")
            i += 1
        elif pending:
            yield tuple(pending + [end])
            pending = []
        while i < len(line):
            ch = line[i]
            if ch.isspace():
                i += 1
                continue
            if ch in ";$":
                break
            pos = Position(filename, line_number, i + 1)
            if ch == '"':
                try:
                    value, stop = _STRING.raw_decode(line, i)
                except json.JSONDecodeError as exc:
                    raise NetlistSyntaxError(Position(filename, line_number, exc.pos + 1),
                                             "expected a valid double-quoted string") from None
                pending.append(Token("quoted", value, pos))
                i = stop
            elif ch == "*" and line.startswith("**", i):
                pending.append(Token("symbol", "**", pos))
                i += 2
            elif ch in "()+-*/^{}=,":
                pending.append(Token("symbol", ch, pos))
                i += 1
            else:
                match = _EXP_SIGN.match(line, i) or _WORD.match(line, i)
                if not match:
                    raise NetlistSyntaxError(pos, f"unexpected character {ch!r}; expected a name, value or operator")
                pending.append(Token("word", match[0], pos))
                i = match.end()
        end = Token("end", "", Position(filename, line_number, i + 1))
    if pending:
        yield tuple(pending + [end])


class Cursor:
    def __init__(self, tokens):
        self.tokens = tokens
        self.i = 0

    @property
    def token(self):
        return self.tokens[self.i]

    @property
    def done(self):
        return self.token.kind == "end"

    def is_(self, text):
        return self.token.kind in ("symbol", "word") and self.token.text.lower() == text.lower()

    def eat(self, text):
        if self.is_(text):
            self.i += 1
            return True
        return False

    def take(self):
        token = self.token
        if self.done:
            self.error("expected another field")
        self.i += 1
        return token

    def require(self, text):
        if not self.eat(text):
            self.error(f"expected {text!r}")

    def name(self, what="name"):
        t = self.token
        if t.kind not in ("word", "quoted") or not t.text:
            self.error(f"expected {what}")
        self.i += 1
        return t.text if t.kind == "quoted" else t.text.lower()

    def assignment(self):
        return (self.token.kind in ("word", "quoted")
                and self.tokens[self.i + 1].kind == "symbol" and self.tokens[self.i + 1].text == "=")

    def finish(self):
        if not self.done:
            self.error("expected end of card")

    def error(self, message):
        t = self.token
        found = "end of card" if self.done else repr(t.text)
        raise NetlistSyntaxError(t.pos, f"{message}, found {found}")
