"""Scan JavaScript text for function spans and module-purpose headers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TARGET_FUNC_LINES = 60
_EXCLUDE_WORDS = "await case catch class const delete do else export finally for function if import in instanceof "
_EXCLUDE_WORDS += "let new of return super switch throw try typeof var void while with yield"
_METHOD_EXCLUDE = frozenset(_EXCLUDE_WORDS.split())
_REGEX_OK_IDENTS = frozenset("await case delete in instanceof new of return throw typeof void yield".split())


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int


@dataclass(frozen=True)
class JsFunction:
    name: str
    start_line: int
    end_line: int

    @property
    def span(self) -> int:
        return self.end_line - self.start_line + 1


@dataclass(frozen=True)
class _Candidate:
    name: str
    start_idx: int
    body_idx: int
    anonymous: bool = False


class _Lexer:
    def __init__(self, text):
        self.text, self.n, self.i, self.line = text, len(text), 0, 1
        self.tokens, self.stack = [], []

    def run(self):
        while self.i < self.n:
            self._step()
        return self.tokens

    def _step(self):
        if self.stack and self.stack[-1][0] == "template":
            self._step_template()
        else:
            self._step_code()

    def _emit(self, kind, value, line=None):
        self.tokens.append(Token(kind, value, self.line if line is None else line))

    def _step_code(self):
        ch = self.text[self.i]
        if ch in " \t\r":
            self.i += 1
        elif ch == "\n":
            self.line += 1
            self.i += 1
        elif self.text.startswith("//", self.i):
            self._skip_line_comment()
        elif self.text.startswith("/*", self.i):
            self._skip_block_comment()
        elif ch in "'\"":
            self._skip_string(ch)
        elif ch == "`":
            self.i += 1
            self.stack.append(["template", 0])
        elif ch == "/" and self._regex_allowed():
            self._skip_regex()
        elif ch in "{}":
            self._brace(ch)
        elif ch.isalpha() or ch in "_$":
            self._read_word(False)
        elif ch.isdigit():
            self._read_word(True)
        elif self.text.startswith("=>", self.i):
            self._emit("punct", "=>")
            self.i += 2
        else:
            self._emit("punct", ch)
            self.i += 1

    def _brace(self, ch):
        emit = True
        if self.stack and self.stack[-1][0] == "interp":
            frame = self.stack[-1]
            if ch == "{":
                frame[1] += 1
            else:
                frame[1] -= 1
                emit = frame[1] > 0
                if not emit:
                    self.stack.pop()
        if emit:
            self._emit("punct", ch)
        self.i += 1

    def _regex_allowed(self):
        if not self.tokens:
            return True
        prev = self.tokens[-1]
        if prev.kind == "id":
            return prev.value in _REGEX_OK_IDENTS
        if prev.kind == "atom":
            return False
        return prev.value not in (")", "]", "}")

    def _read_word(self, atom):
        start = self.i
        line = self.line
        extra = "._$" if atom else "_$"
        while self.i < self.n and (self.text[self.i].isalnum() or self.text[self.i] in extra):
            self.i += 1
        self._emit("atom" if atom else "id", self.text[start : self.i], line)

    def _skip_line_comment(self):
        while self.i < self.n and self.text[self.i] != "\n":
            self.i += 1

    def _skip_block_comment(self):
        self.i += 2
        while self.i < self.n and not self.text.startswith("*/", self.i):
            if self.text[self.i] == "\n":
                self.line += 1
            self.i += 1
        self.i = min(self.n, self.i + 2)

    def _escape(self):
        if self.i + 1 < self.n and self.text[self.i + 1] == "\n":
            self.line += 1
        self.i += 2

    def _skip_string(self, quote):
        self.i += 1
        while self.i < self.n:
            ch = self.text[self.i]
            if ch == "\\":
                self._escape()
            elif ch == quote:
                self.i += 1
                break
            elif ch == "\n":
                self.line += 1
                self.i += 1
                break
            else:
                self.i += 1
        self._emit("atom", quote)

    def _skip_regex(self):
        self.i += 1
        in_class = False
        done = False
        while self.i < self.n and not done:
            ch = self.text[self.i]
            if ch == "\n":
                break
            elif ch == "\\":
                self.i += 2
            elif ch == "[":
                in_class = True
                self.i += 1
            elif ch == "]":
                in_class = False
                self.i += 1
            elif ch == "/" and not in_class:
                self.i += 1
                while self.i < self.n and self.text[self.i].isalpha():
                    self.i += 1
                done = True
            else:
                self.i += 1
        self._emit("atom", "/")

    def _step_template(self):
        ch = self.text[self.i]
        if ch == "\\":
            self._escape()
        elif ch == "`":
            self.i += 1
            self.stack.pop()
        elif self.text.startswith("${", self.i):
            self.i += 2
            self.stack.append(["interp", 1])
        else:
            if ch == "\n":
                self.line += 1
            self.i += 1


def _val(tokens, i):
    return tokens[i].value if 0 <= i < len(tokens) else ""


def _is_id(tokens, i, *vals):
    if not (0 <= i < len(tokens)) or tokens[i].kind != "id":
        return False
    return not vals or tokens[i].value in vals


def _matches(tokens, opening, closing):
    result = {}
    stack = []
    for idx, tok in enumerate(tokens):
        if tok.value == opening:
            stack.append(idx)
        elif tok.value == closing and stack:
            start = stack.pop()
            result[start] = idx
            result[idx] = start
    return result


def _arrow_body(tokens, i, paren):
    j = i
    if _is_id(tokens, j, "async") and _val(tokens, j + 1) != "=>":
        j += 1
    if _val(tokens, j) == "(":
        close = paren.get(j)
        if close is not None and _val(tokens, close + 1) == "=>" and _val(tokens, close + 2) == "{":
            return close + 2
        return None
    if _is_id(tokens, j) and _val(tokens, j + 1) == "=>" and _val(tokens, j + 2) == "{":
        return j + 2
    return None


def _function_body(tokens, i, paren):
    j = i + 1
    if _val(tokens, j) == "*":
        j += 1
    name, anonymous = "<anonymous>", True
    if _is_id(tokens, j):
        name, anonymous, j = _val(tokens, j), False, j + 1
    if _val(tokens, j) != "(":
        return None
    close = paren.get(j)
    if close is None or _val(tokens, close + 1) != "{":
        return None
    return name, anonymous, close + 1


def _assigned_body(tokens, j, paren):
    body = _arrow_body(tokens, j, paren)
    if body is not None:
        return body
    if _is_id(tokens, j, "async"):
        j += 1
    if _is_id(tokens, j, "function"):
        parsed = _function_body(tokens, j, paren)
        if parsed is not None:
            return parsed[2]
    return None


def _match_function_at(tokens, i, paren):
    j = i
    if _is_id(tokens, j, "export"):
        j += 1
        if _is_id(tokens, j, "default"):
            j += 1
    if _is_id(tokens, j, "async"):
        j += 1
    if not _is_id(tokens, j, "function"):
        return None
    parsed = _function_body(tokens, j, paren)
    if parsed is None:
        return None
    return _Candidate(parsed[0], i, parsed[2], parsed[1])


def _match_var_at(tokens, i, paren):
    if not _is_id(tokens, i, "const", "let", "var"):
        return None
    if not _is_id(tokens, i + 1) or _val(tokens, i + 2) != "=":
        return None
    body = _assigned_body(tokens, i + 3, paren)
    return _Candidate(_val(tokens, i + 1), i, body) if body is not None else None


def _match_property_at(tokens, i, paren):
    if not _is_id(tokens, i) or _val(tokens, i + 1) != ":":
        return None
    body = _assigned_body(tokens, i + 2, paren)
    return _Candidate(_val(tokens, i), i, body) if body is not None else None


def _match_method_at(tokens, i, paren):
    if _val(tokens, i - 1) == ".":
        return None
    j = i
    if _is_id(tokens, j, "async", "get", "set") and (_is_id(tokens, j + 1) or _val(tokens, j + 1) == "*"):
        j += 1
    if _val(tokens, j) == "*":
        j += 1
    if not _is_id(tokens, j) or _val(tokens, j) in _METHOD_EXCLUDE or _val(tokens, j + 1) != "(":
        return None
    close = paren.get(j + 1)
    if close is None or _val(tokens, close + 1) != "{":
        return None
    return _Candidate(_val(tokens, j), i, close + 1)


def _match_anonymous_at(tokens, i, paren):
    body = _arrow_body(tokens, i, paren)
    if body is not None and _val(tokens, i) == "(":
        return _Candidate("<anonymous>", i, body, True)
    return None


_MATCHERS = (_match_var_at, _match_function_at, _match_property_at, _match_method_at, _match_anonymous_at)


def _collect_candidates(tokens, paren):
    found = {}
    for i in range(len(tokens)):
        for matcher in _MATCHERS:
            cand = matcher(tokens, i, paren)
            if cand is not None and cand.body_idx not in found:
                found[cand.body_idx] = cand
                break
    return found


def scan_js_text(text: str) -> list[JsFunction]:
    tokens = _Lexer(text).run()
    paren = _matches(tokens, "(", ")")
    brace = _matches(tokens, "{", "}")
    results = []
    for cand in _collect_candidates(tokens, paren).values():
        end_idx = brace.get(cand.body_idx)
        if end_idx is None:
            continue
        fn = JsFunction(cand.name, tokens[cand.start_idx].line, tokens[end_idx].line)
        if cand.anonymous and fn.span <= TARGET_FUNC_LINES:
            continue
        results.append(fn)
    results.sort(key=lambda fn: (fn.start_line, fn.end_line, fn.name))
    return results


find_js_functions = js_functions = scan_js_text


def scan_js_file(path):
    return scan_js_text(Path(path).read_text(encoding="utf-8", errors="replace"))


def _block_header(lines, idx):
    parts = []
    while idx < len(lines):
        text = lines[idx].strip().removeprefix("/*").removesuffix("*/").strip().lstrip("*").strip()
        if text:
            parts.append(text)
        done = "*/" in lines[idx]
        idx += 1
        if done:
            break
    return " ".join(parts)


def _line_header(lines, idx):
    parts = []
    while idx < len(lines) and lines[idx].strip().startswith("//"):
        text = lines[idx].strip()[2:].strip()
        if text:
            parts.append(text)
        idx += 1
    return " ".join(parts)


def js_header_ok(text: str) -> bool:
    lines = text.splitlines()
    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if idx >= len(lines):
        return False
    first = lines[idx].strip()
    if first.startswith("/*"):
        header = _block_header(lines, idx)
    elif first.startswith("//"):
        header = _line_header(lines, idx)
    else:
        return False
    return len(header.split(".", 1)[0].strip()) >= 10


has_js_header = js_module_header_ok = js_header_ok
