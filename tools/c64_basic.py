"""A compact Commodore 64 BASIC interpreter written in Python.

This script implements a small-but-practical subset of Commodore 64 BASIC.
It supports storing line-numbered programs, running them, and using a
miniature immediate-mode REPL that behaves in a familiar way:

* ENTERING LINES WITH NUMBERS stores them in the program. Existing numbers
  are replaced.
* Typing `RUN` executes the stored program from the lowest line number.
* Typing `LIST` prints the current program.
* Typing `NEW` clears the program. `EXIT` or `QUIT` leaves the REPL.

Statements implemented inside a program:

* LET/assignment:        `LET A = 10` or `A = 10`
* PRINT:                 `PRINT A`, `PRINT "HELLO";A`
* INPUT:                 `INPUT "AGE";A` or `INPUT A,B$`
* IF/THEN:               `IF A>10 THEN 200` or `IF A=1 THEN PRINT "ONE"`
* FOR/NEXT loops:        `FOR I=1 TO 10 STEP 2` and `NEXT I`
* GOTO and GOSUB/RETURN: `GOTO 100`, `GOSUB 500`, `RETURN`
* END:                   terminates the program early.
* REM:                   comment to end of line.

All variables are case-insensitive. Variables ending in `$` hold strings; all
other variables hold floating-point numbers. Arithmetic and string operators
behave similarly to the original BASIC, returning `1` for true relational
comparisons and `0` for false.

Usage examples
--------------

Run the interpreter interactively:

```
python3 tools/c64_basic.py
```

Run a program from a text file (one statement list per line with numbers):

```
python3 tools/c64_basic.py --program examples/c64/hello.bas
```

The code is intentionally self-contained and free of external dependencies so
that it can be used in constrained environments.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union


class BasicSyntaxError(Exception):
    """Raised when a program contains invalid syntax."""


class BasicRuntimeError(Exception):
    """Raised when a runtime error occurs (e.g., bad variable or GOSUB stack)."""


Number = float
Value = Union[Number, str]


# --------------------------- Tokenization helpers ---------------------------


@dataclasses.dataclass
class Token:
    kind: str
    value: str

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"Token({self.kind!r}, {self.value!r})"


KEYWORDS = {
    "PRINT",
    "?",
    "LET",
    "IF",
    "THEN",
    "GOTO",
    "GOSUB",
    "RETURN",
    "FOR",
    "TO",
    "STEP",
    "NEXT",
    "INPUT",
    "END",
    "REM",
}

REL_OPS = {"=", "<>", "<=", ">=", "<", ">"}
MATH_OPS = {"+", "-", "*", "/", "^"}


def tokenize(source: str) -> List[Token]:
    tokens: List[Token] = []
    i = 0
    while i < len(source):
        ch = source[i]
        if ch.isspace():
            i += 1
            continue
        if ch == '"':
            end = i + 1
            buf: List[str] = []
            while end < len(source):
                if source[end] == '"':
                    break
                buf.append(source[end])
                end += 1
            else:
                raise BasicSyntaxError("Unterminated string literal")
            tokens.append(Token("STRING", "".join(buf)))
            i = end + 1
            continue
        if ch.isdigit():
            end = i + 1
            while end < len(source) and (source[end].isdigit() or source[end] == "."):
                end += 1
            tokens.append(Token("NUMBER", source[i:end]))
            i = end
            continue
        if ch.isalpha() or ch == "_":
            end = i + 1
            while end < len(source) and (source[end].isalnum() or source[end] in {"_", "$"}):
                end += 1
            text = source[i:end].upper()
            kind = "KEYWORD" if text in KEYWORDS else "IDENT"
            tokens.append(Token(kind, text))
            i = end
            continue
        # two-character relational operators
        if source.startswith("<=", i) or source.startswith(">=", i) or source.startswith("<>", i):
            tokens.append(Token("RELOP", source[i : i + 2]))
            i += 2
            continue
        if ch in "=<>":
            tokens.append(Token("RELOP", ch))
            i += 1
            continue
        if ch in MATH_OPS or ch in {",", ";", "(", ")", "=", ":"}:
            tokens.append(Token("OP", ch))
            i += 1
            continue
        raise BasicSyntaxError(f"Unexpected character: {ch!r}")
    return tokens


class TokenStream:
    def __init__(self, tokens: Sequence[Token]):
        self.tokens = list(tokens)
        self.pos = 0

    def peek(self) -> Optional[Token]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def advance(self) -> Token:
        tok = self.peek()
        if tok is None:
            raise BasicSyntaxError("Unexpected end of line")
        self.pos += 1
        return tok

    def match(self, *values: str) -> bool:
        tok = self.peek()
        if tok and tok.value in values:
            self.advance()
            return True
        return False


# --------------------------- Expression parsing -----------------------------


Expr = Union[Tuple[str, str, "Expr", "Expr"], Tuple[str, str, "Expr"], Value, str]


def parse_expression(ts: TokenStream) -> Expr:
    return _parse_relational(ts)


def _parse_relational(ts: TokenStream) -> Expr:
    left = _parse_term(ts)
    tok = ts.peek()
    if tok and tok.kind == "RELOP":
        op = ts.advance().value
        right = _parse_term(ts)
        return ("rel", op, left, right)
    return left


def _parse_term(ts: TokenStream) -> Expr:
    expr = _parse_factor(ts)
    while True:
        tok = ts.peek()
        if tok and tok.kind == "OP" and tok.value in {"+", "-"}:
            op = ts.advance().value
            right = _parse_factor(ts)
            expr = ("bin", op, expr, right)
        else:
            break
    return expr


def _parse_factor(ts: TokenStream) -> Expr:
    expr = _parse_unary(ts)
    while True:
        tok = ts.peek()
        if tok and tok.kind == "OP" and tok.value in {"*", "/"}:
            op = ts.advance().value
            right = _parse_unary(ts)
            expr = ("bin", op, expr, right)
        else:
            break
    return expr


def _parse_unary(ts: TokenStream) -> Expr:
    if ts.match("+"):
        return _parse_unary(ts)
    if ts.match("-"):
        return ("unary", "-", _parse_unary(ts))
    return _parse_power(ts)


def _parse_power(ts: TokenStream) -> Expr:
    left = _parse_primary(ts)
    tok = ts.peek()
    if tok and tok.kind == "OP" and tok.value == "^":
        ts.advance()
        right = _parse_unary(ts)
        return ("bin", "^", left, right)
    return left


def _parse_primary(ts: TokenStream) -> Expr:
    tok = ts.advance()
    if tok.kind == "NUMBER":
        return float(tok.value)
    if tok.kind == "STRING":
        return tok.value
    if tok.kind in {"IDENT", "KEYWORD"}:
        # IDENT and keyword tokens can both be variable names if unknown keyword.
        return ("var", tok.value)
    if tok.kind == "OP" and tok.value == "(":
        expr = parse_expression(ts)
        if not ts.match(")"):
            raise BasicSyntaxError("Missing closing parenthesis")
        return expr
    raise BasicSyntaxError(f"Unexpected token {tok.value!r}")


def eval_expression(expr: Expr, variables: Dict[str, Value]) -> Value:
    if isinstance(expr, (float, int, str)):
        return expr
    kind = expr[0]
    if kind == "var":
        name = expr[1]
        try:
            return variables[name]
        except KeyError:
            raise BasicRuntimeError(f"UNDEFINED VARIABLE {name}")
    if kind == "unary":
        _, op, inner = expr
        val = eval_expression(inner, variables)
        if not isinstance(val, (int, float)):
            raise BasicRuntimeError("TYPE MISMATCH")
        return -float(val)
    if kind == "bin":
        _, op, left_raw, right_raw = expr
        left = eval_expression(left_raw, variables)
        right = eval_expression(right_raw, variables)
        if op == "+":
            if isinstance(left, str) or isinstance(right, str):
                return str(left) + str(right)
            return float(left) + float(right)
        if op == "-":
            _ensure_numeric(left)
            _ensure_numeric(right)
            return float(left) - float(right)
        if op == "*":
            _ensure_numeric(left)
            _ensure_numeric(right)
            return float(left) * float(right)
        if op == "/":
            _ensure_numeric(left)
            _ensure_numeric(right)
            if float(right) == 0:
                raise BasicRuntimeError("DIVISION BY ZERO")
            return float(left) / float(right)
        if op == "^":
            _ensure_numeric(left)
            _ensure_numeric(right)
            return math.pow(float(left), float(right))
    if kind == "rel":
        _, op, left_raw, right_raw = expr
        left = eval_expression(left_raw, variables)
        right = eval_expression(right_raw, variables)
        result = _compare(op, left, right)
        return 1.0 if result else 0.0
    raise BasicRuntimeError(f"Unknown expression node {expr}")


def _compare(op: str, left: Value, right: Value) -> bool:
    if type(left) != type(right):
        # mimic loose BASIC behavior by stringifying different types
        left = str(left)
        right = str(right)
    if op == "=":
        return left == right
    if op == "<>":
        return left != right
    if op == "<":
        return left < right
    if op == ">":
        return left > right
    if op == "<=":
        return left <= right
    if op == ">=":
        return left >= right
    raise BasicRuntimeError(f"Unknown relational operator {op}")


def _ensure_numeric(value: Value) -> None:
    if not isinstance(value, (int, float)):
        raise BasicRuntimeError("TYPE MISMATCH")


# ------------------------------ Statements ---------------------------------


Statement = Union[
    Tuple[str, List[Tuple[Expr, Optional[str]]]],  # PRINT
    Tuple[str, str, Expr],  # LET
    Tuple[str, Optional[str], List[str]],  # INPUT
    Tuple[str, Expr, Union[int, "Statement", None]],  # IF
    Tuple[str, int],  # GOTO
    Tuple[str, int],  # GOSUB
    Tuple[str],  # RETURN
    Tuple[str],  # END
    Tuple[str, str, Expr, Expr, Expr],  # FOR
    Tuple[str, Optional[str]],  # NEXT
    Tuple[str],  # REM
]


def parse_statement(text: str) -> Statement:
    tokens = tokenize(text)
    if not tokens:
        raise BasicSyntaxError("Empty statement")
    ts = TokenStream(tokens)
    first = ts.advance()
    keyword = first.value.upper()

    if keyword in {"PRINT", "?"}:
        exprs: List[Tuple[Expr, Optional[str]]] = []
        if ts.peek() is None:
            return ("PRINT", exprs)
        while True:
            expr = parse_expression(ts)
            sep = None
            tok = ts.peek()
            if tok and tok.kind == "OP" and tok.value in {",", ";"}:
                sep = tok.value
                ts.advance()
            exprs.append((expr, sep))
            if sep is None:
                break
            if ts.peek() is None:
                break
        return ("PRINT", exprs)

    if keyword == "REM":
        return ("REM",)

    if keyword == "INPUT":
        prompt: Optional[str] = None
        vars_start = ts.peek()
        if vars_start and vars_start.kind == "STRING":
            prompt = vars_start.value
            ts.advance()
            if ts.match(";"):
                pass
        identifiers = _parse_var_list(ts)
        return ("INPUT", prompt, identifiers)

    if keyword in {"LET"}:
        target_token = ts.advance()
        if target_token.kind not in {"IDENT", "KEYWORD"}:
            raise BasicSyntaxError("Expected variable name after LET")
        if not ts.match("="):
            raise BasicSyntaxError("Expected '=' in assignment")
        expr = parse_expression(ts)
        return ("LET", target_token.value, expr)

    if first.kind in {"IDENT", "KEYWORD"} and keyword != "FOR":
        # Handle implied LET without keyword.
        ts.pos -= 1
        target = ts.advance()
        if not ts.match("="):
            raise BasicSyntaxError("Expected '=' in assignment")
        expr = parse_expression(ts)
        return ("LET", target.value, expr)

    if keyword == "IF":
        condition = parse_expression(ts)
        then_tok = ts.advance()
        if then_tok.value != "THEN":
            raise BasicSyntaxError("Expected THEN in IF statement")
        if ts.peek() is None:
            raise BasicSyntaxError("Missing THEN target")
        # target can be line number or inline statement
        rest_tokens = ts.tokens[ts.pos :]
        if len(rest_tokens) == 1 and rest_tokens[0].kind == "NUMBER":
            target_line = int(rest_tokens[0].value)
            return ("IF", condition, target_line)
        inline_statement = parse_statement(" ".join(tok.value for tok in rest_tokens))
        return ("IF", condition, inline_statement)

    if keyword == "GOTO":
        line_token = ts.advance()
        if line_token.kind != "NUMBER":
            raise BasicSyntaxError("Expected line number after GOTO")
        return ("GOTO", int(line_token.value))

    if keyword == "GOSUB":
        line_token = ts.advance()
        if line_token.kind != "NUMBER":
            raise BasicSyntaxError("Expected line number after GOSUB")
        return ("GOSUB", int(line_token.value))

    if keyword == "RETURN":
        return ("RETURN",)

    if keyword == "END":
        return ("END",)

    if keyword == "FOR":
        var_token = ts.advance()
        if var_token.kind not in {"IDENT", "KEYWORD"}:
            raise BasicSyntaxError("Expected variable name in FOR")
        if not ts.match("="):
            raise BasicSyntaxError("Expected '=' after FOR variable")
        start_expr = parse_expression(ts)
        to_tok = ts.advance()
        if to_tok.value != "TO":
            raise BasicSyntaxError("Expected TO in FOR statement")
        end_expr = parse_expression(ts)
        step_expr: Expr = 1.0
        if ts.peek() and ts.peek().value == "STEP":
            ts.advance()
            step_expr = parse_expression(ts)
        return ("FOR", var_token.value, start_expr, end_expr, step_expr)

    if keyword == "NEXT":
        var_name: Optional[str] = None
        if ts.peek() and ts.peek().kind in {"IDENT", "KEYWORD"}:
            var_name = ts.advance().value
        return ("NEXT", var_name)

    raise BasicSyntaxError(f"Unknown statement {keyword}")


def _parse_var_list(ts: TokenStream) -> List[str]:
    names: List[str] = []
    while True:
        tok = ts.advance()
        if tok.kind not in {"IDENT", "KEYWORD"}:
            raise BasicSyntaxError("Expected variable name in INPUT")
        names.append(tok.value)
        if not ts.match(","):
            break
    if ts.peek() is not None:
        raise BasicSyntaxError("Unexpected extra tokens in INPUT")
    return names


def split_statements(text: str) -> List[str]:
    parts: List[str] = []
    current: List[str] = []
    in_string = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == '"':
            in_string = not in_string
            current.append(ch)
            i += 1
            continue
        if ch == ":" and not in_string:
            piece = "".join(current).strip()
            if piece:
                parts.append(piece)
            current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    piece = "".join(current).strip()
    if piece:
        parts.append(piece)
    return parts


def parse_program_line(raw_line: str) -> Tuple[int, List[Statement]]:
    if not raw_line.strip():
        raise BasicSyntaxError("Blank lines cannot be part of a program")
    first_space = raw_line.strip().split(maxsplit=1)
    if not first_space:
        raise BasicSyntaxError("Missing line number")
    try:
        number = int(first_space[0])
    except ValueError as exc:  # pragma: no cover - guardrail
        raise BasicSyntaxError("Program lines must start with a number") from exc
    after_number = raw_line.strip()[len(first_space[0]) :].lstrip()
    statements_text = split_statements(after_number)
    statements = [parse_statement(stmt_text) for stmt_text in statements_text]
    return number, statements


# ----------------------------- Interpreter ---------------------------------


@dataclasses.dataclass
class ForFrame:
    var: str
    end_value: Number
    step: Number
    resume_line: int
    resume_stmt: int


class BasicInterpreter:
    def __init__(self) -> None:
        self.program: Dict[int, List[Statement]] = {}
        self.variables: Dict[str, Value] = {}
        self.gosub_stack: List[Tuple[int, int]] = []  # (line_index, stmt_index)
        self.for_stack: List[ForFrame] = []

    # -- Program management --
    def load_program(self, lines: Iterable[str]) -> None:
        for raw in lines:
            raw = raw.rstrip("\n")
            if not raw.strip():
                continue
            number, statements = parse_program_line(raw)
            self.program[number] = statements

    def list_program(self) -> str:
        parts = []
        for line_no in sorted(self.program):
            statements = self.program[line_no]
            rendered = []
            for stmt in statements:
                rendered.append(self._render_statement(stmt))
            parts.append(f"{line_no} {' : '.join(rendered)}")
        return "\n".join(parts)

    def _render_statement(self, stmt: Statement) -> str:  # pragma: no cover - display
        kind = stmt[0]
        if kind == "PRINT":
            exprs = []
            for expr, sep in stmt[1]:
                exprs.append(_expr_to_text(expr))
                if sep:
                    exprs.append(sep)
            return "PRINT " + " ".join(exprs)
        if kind == "LET":
            return f"{stmt[1]} = {_expr_to_text(stmt[2])}"
        if kind == "INPUT":
            prompt, names = stmt[1], stmt[2]
            prefix = f'"{prompt}"; ' if prompt is not None else ""
            return f"INPUT {prefix}{','.join(names)}"
        if kind == "IF":
            condition, target = stmt[1], stmt[2]
            if isinstance(target, int):
                return f"IF {_expr_to_text(condition)} THEN {target}"
            return f"IF {_expr_to_text(condition)} THEN {_expr_to_text(target)}"
        if kind == "GOTO":
            return f"GOTO {stmt[1]}"
        if kind == "GOSUB":
            return f"GOSUB {stmt[1]}"
        if kind == "RETURN":
            return "RETURN"
        if kind == "END":
            return "END"
        if kind == "FOR":
            _, var, start, end, step = stmt
            text = f"FOR {var} = {_expr_to_text(start)} TO {_expr_to_text(end)}"
            if step != 1.0:
                text += f" STEP {_expr_to_text(step)}"
            return text
        if kind == "NEXT":
            return "NEXT" if stmt[1] is None else f"NEXT {stmt[1]}"
        if kind == "REM":
            return "REM"
        return str(stmt)

    # -- Execution --
    def run(self) -> None:
        ordered_lines = sorted(self.program)
        if not ordered_lines:
            print("NO PROGRAM LOADED")
            return
        self.variables = {}
        self.gosub_stack = []
        self.for_stack = []
        line_map = {line_no: idx for idx, line_no in enumerate(ordered_lines)}
        line_idx = 0
        stmt_idx = 0
        while line_idx < len(ordered_lines):
            line_no = ordered_lines[line_idx]
            statements = self.program[line_no]
            if stmt_idx >= len(statements):
                line_idx += 1
                stmt_idx = 0
                continue
            stmt = statements[stmt_idx]
            outcome = self.execute_statement(stmt, line_idx, stmt_idx, line_map, ordered_lines)
            if outcome is None:
                stmt_idx += 1
            else:
                line_idx, stmt_idx = outcome

    def execute_statement(
        self,
        stmt: Statement,
        line_idx: int,
        stmt_idx: int,
        line_map: Dict[int, int],
        ordered_lines: List[int],
    ) -> Optional[Tuple[int, int]]:
        kind = stmt[0]
        if kind == "PRINT":
            output_parts: List[str] = []
            exprs = stmt[1]
            for expr, sep in exprs:
                value = eval_expression(expr, self.variables)
                output_parts.append(self._format_value(value))
                if sep == ",":
                    output_parts.append("\t")
            end = "\n"
            if exprs and exprs[-1][1] in {",", ";"}:
                end = ""
            print("".join(output_parts), end=end)
            return None

        if kind == "LET":
            _, var, expr = stmt
            value = eval_expression(expr, self.variables)
            if var.endswith("$"):
                self.variables[var] = str(value)
            else:
                if isinstance(value, str):
                    raise BasicRuntimeError("TYPE MISMATCH")
                self.variables[var] = float(value)
            return None

        if kind == "INPUT":
            prompt, names = stmt[1], stmt[2]
            if prompt is None:
                prompt_text = "? "
            else:
                prompt_text = f"{prompt}? "
            for name in names:
                while True:
                    raw = input(prompt_text)
                    try:
                        if name.endswith("$"):
                            value: Value = raw
                        else:
                            value = float(raw)
                        self.variables[name] = value
                        break
                    except ValueError:
                        print("?REDO FROM START")
            return None

        if kind == "IF":
            _, condition, target = stmt
            result = eval_expression(condition, self.variables)
            truthy = bool(result)
            if not truthy:
                return None
            if isinstance(target, int):
                return self._jump_to_line(target, line_map)
            # inline statement target
            self.execute_statement(target, line_idx, stmt_idx, line_map, ordered_lines)
            return None

        if kind == "GOTO":
            return self._jump_to_line(stmt[1], line_map)

        if kind == "GOSUB":
            self.gosub_stack.append((line_idx, stmt_idx))
            return self._jump_to_line(stmt[1], line_map)

        if kind == "RETURN":
            if not self.gosub_stack:
                raise BasicRuntimeError("RETURN WITHOUT GOSUB")
            return_line, return_stmt = self.gosub_stack.pop()
            return return_line + 1 if return_stmt + 1 >= len(self.program[ordered_lines[return_line]]) else (return_line, return_stmt + 1)

        if kind == "END":
            # Jump beyond last line to halt execution.
            return (len(ordered_lines), 0)

        if kind == "FOR":
            _, var, start_expr, end_expr, step_expr = stmt
            start_val = eval_expression(start_expr, self.variables)
            end_val = eval_expression(end_expr, self.variables)
            step_val = eval_expression(step_expr, self.variables)
            if isinstance(start_val, str) or isinstance(end_val, str) or isinstance(step_val, str):
                raise BasicRuntimeError("TYPE MISMATCH")
            self.variables[var] = float(start_val)
            frame = ForFrame(var, float(end_val), float(step_val), line_idx, stmt_idx)
            self.for_stack.append(frame)
            return None

        if kind == "NEXT":
            _, maybe_var = stmt
            if not self.for_stack:
                raise BasicRuntimeError("NEXT WITHOUT FOR")
            frame = self.for_stack[-1]
            if maybe_var is not None and maybe_var != frame.var:
                raise BasicRuntimeError("MISMATCHED NEXT")
            self.variables[frame.var] = self.variables.get(frame.var, 0) + frame.step
            current = self.variables[frame.var]
            if (frame.step >= 0 and current <= frame.end_value) or (frame.step < 0 and current >= frame.end_value):
                # loop continues: jump to statement after FOR
                line, stmt_index = frame.resume_line, frame.resume_stmt
                return (line, stmt_index + 1)
            self.for_stack.pop()
            return None

        if kind == "REM":
            return None

        raise BasicRuntimeError(f"Unsupported statement {stmt}")

    def _jump_to_line(self, target_line: int, line_map: Dict[int, int]) -> Tuple[int, int]:
        if target_line not in line_map:
            raise BasicRuntimeError(f"UNDEFINED LINE {target_line}")
        return (line_map[target_line], 0)

    def _format_value(self, value: Value) -> str:
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)


def _expr_to_text(expr: Expr) -> str:  # pragma: no cover - display helper
    if isinstance(expr, str):
        return f'"{expr}"'
    if isinstance(expr, (float, int)):
        return str(expr)
    kind = expr[0]
    if kind == "var":
        return expr[1]
    if kind == "unary":
        return f"-{_expr_to_text(expr[2])}"
    if kind == "bin":
        return f"{_expr_to_text(expr[2])} {expr[1]} {_expr_to_text(expr[3])}"
    if kind == "rel":
        return f"{_expr_to_text(expr[2])} {expr[1]} {_expr_to_text(expr[3])}"
    return str(expr)


# ------------------------------- CLI / REPL --------------------------------


PROMPT = "READY.\n> "


def repl() -> None:
    interpreter = BasicInterpreter()
    print(PROMPT, end="")
    while True:
        try:
            line = input()
        except EOFError:
            print()
            break
        stripped = line.strip()
        if not stripped:
            print("> ", end="", flush=True)
            continue
        upper = stripped.upper()
        if upper in {"EXIT", "QUIT"}:
            break
        try:
            if stripped[0].isdigit():
                number, statements = parse_program_line(stripped)
                interpreter.program[number] = statements
                print("> ", end="", flush=True)
                continue
            if upper == "RUN":
                interpreter.run()
                print(PROMPT, end="")
                continue
            if upper == "LIST":
                print(interpreter.list_program())
                print("> ", end="", flush=True)
                continue
            if upper == "NEW":
                interpreter.program.clear()
                interpreter.variables.clear()
                interpreter.gosub_stack.clear()
                interpreter.for_stack.clear()
                print(PROMPT, end="")
                continue
            # Immediate statement execution (no line number)
            statement = parse_statement(stripped)
            interpreter.execute_statement(statement, 0, 0, {}, [])
        except (BasicSyntaxError, BasicRuntimeError) as exc:
            print(f"?{exc}")
        print("> ", end="", flush=True)


def run_file(path: str) -> None:
    interpreter = BasicInterpreter()
    with open(path, "r", encoding="utf-8") as f:
        interpreter.load_program(f)
    interpreter.run()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run a small Commodore 64 BASIC interpreter.")
    parser.add_argument("--program", help="Path to a text file containing a BASIC program.")
    args = parser.parse_args(argv)
    try:
        if args.program:
            run_file(args.program)
        else:
            repl()
    except (BasicSyntaxError, BasicRuntimeError) as exc:
        print(f"?{exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
