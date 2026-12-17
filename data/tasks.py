"""
data/tasks.py — shared by data_prep.py, SFT, GRPO and evaluation, so formats and rewards cannot drift.

Contents
--------
* Special tokens + chat format:    <|user|>{question}\\n<|assistant|><think>{reasoning}</think>\\n\\boxed{answer}<|endoftext|>
* load_tokenizer / special_ids
* Answer handling:                  extract_boxed, to_fraction, answers_match (exact rational match, no SymPy needed)
* Format checker + reward:          parse_completion, reward  (1.0 correct+format / 0.1 format only / 0.0 otherwise)
* GRPO task generators (seeded):    make_arith, make_countdown, generate_problems; safe verify_countdown (AST, no eval)
* Synthetic pretraining documents:  synthetic_pretrain_doc (every stated equation is machine-checked in tests)
* SFT record parsers:               parse_gsm8k, parse_metamath, parse_orca (+ extract_final_number)
* Contamination:                    ContaminationFilter (13-gram overlap against GSM8K test)
"""

from __future__ import annotations

import ast
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Dict, Iterable, List, Optional, Tuple

# =============================================================================
# Special tokens & chat format
# =============================================================================
EOS = "<|endoftext|>"
PAD = "<|pad|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
SPECIAL_TOKENS = [EOS, PAD, USER, ASSISTANT, THINK_OPEN, THINK_CLOSE]       # ids 0..5, in this order


def build_prompt(question: str) -> str:
    return f"{USER}{question.strip()}\n{ASSISTANT}"


def build_completion(reasoning: str, answer: str) -> str:
    return f"{THINK_OPEN}{reasoning.strip()}{THINK_CLOSE}\n\\boxed{{{answer.strip()}}}{EOS}"


@dataclass(frozen=True)
class SpecialIds:
    eos: int
    pad: int
    user: int
    assistant: int
    think_open: int
    think_close: int


def load_tokenizer(path: str):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(path)
    special_ids(tok)            # validates
    return tok


def special_ids(tok) -> SpecialIds:
    ids = [tok.token_to_id(t) for t in SPECIAL_TOKENS]
    if ids != list(range(len(SPECIAL_TOKENS))):
        raise ValueError(f"tokenizer special tokens must be ids 0..5 in order {SPECIAL_TOKENS}, got {ids}")
    return SpecialIds(*ids)


# =============================================================================
# Answer handling
# =============================================================================
_FRAC_TEX = re.compile(r"^(-?)\\[dt]?frac\{\s*(-?\d+(?:\.\d+)?)\s*\}\{\s*(-?\d+(?:\.\d+)?)\s*\}$")
_SLASH = re.compile(r"^(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)$")
_PLAIN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")


def extract_boxed(text: str) -> Optional[str]:
    """Content of the LAST \\boxed{...}, with balanced braces. None if absent/unbalanced."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def to_fraction(s: Optional[str]) -> Optional[Fraction]:
    """Parse a numeric answer into an exact Fraction ('1,000', '$12', '0.5', '1/2', '\\frac{1}{2}', '25%')."""
    if s is None:
        return None
    t = s.strip()
    for a, b in (("−", "-"), ("\\$", ""), ("$", ""), ("\\!", ""), ("\\,", ""), ("\\%", "%"),
                 ("\\left", ""), ("\\right", ""), ("{,}", "")):
        t = t.replace(a, b)
    t = t.strip().rstrip(".").strip()
    if t.startswith("\\text{") and t.endswith("}"):
        t = t[6:-1].strip()
    if t.endswith("%"):
        t = t[:-1].strip()
    if t.startswith("(") and t.endswith(")"):
        t = t[1:-1].strip()
    if not t or len(t) > 64:
        return None
    try:
        if _THOUSANDS.match(t):
            return Fraction(t.replace(",", ""))
        if _PLAIN.match(t):
            return Fraction(t)
        m = _SLASH.match(t)
        if m:
            den = Fraction(m.group(2))
            return Fraction(m.group(1)) / den if den != 0 else None
        m = _FRAC_TEX.match(t)
        if m:
            den = Fraction(m.group(3))
            val = Fraction(m.group(2)) / den if den != 0 else None
            return -val if (val is not None and m.group(1)) else val
    except (ValueError, ZeroDivisionError):
        return None
    return None


def answers_match(pred: Optional[str], gold: str) -> bool:
    """Exact rational equality when both parse as numbers; otherwise whitespace/case-insensitive string match."""
    if pred is None:
        return False
    fp, fg = to_fraction(pred), to_fraction(gold)
    if fp is not None and fg is not None:
        return fp == fg
    norm = lambda x: re.sub(r"\s+", "", x).lower()  # noqa: E731
    return bool(norm(pred)) and norm(pred) == norm(gold)


# =============================================================================
# Format checker + reward
# =============================================================================
@dataclass
class ParsedCompletion:
    well_formed: bool
    answer: Optional[str] = None
    reasoning: Optional[str] = None
    reason: str = ""


_FMT_HEAD = re.compile(r"^\s*<think>(?P<reasoning>.*?)</think>\s*\\boxed\{", re.S)


def parse_completion(text: str, require_eos: bool = True) -> ParsedCompletion:
    """
    A completion is well-formed iff (before the first EOS):
        optional whitespace, <think>NON-EMPTY</think>, whitespace, \\boxed{...} (balanced), whitespace, end.
    Exactly one <think>, one </think>, one \\boxed{; no chat-role tokens. A completion cut off by the
    token limit (no EOS) is not well-formed when require_eos=True.
    """
    if require_eos and EOS not in text:
        return ParsedCompletion(False, reason="truncated (no EOS)")
    body = text.split(EOS, 1)[0].replace(PAD, "")
    if USER in body or ASSISTANT in body:
        return ParsedCompletion(False, reason="role token inside completion")
    if body.count(THINK_OPEN) != 1 or body.count(THINK_CLOSE) != 1 or body.count("\\boxed{") != 1:
        return ParsedCompletion(False, reason="needs exactly one <think>, </think>, \\boxed{")
    m = _FMT_HEAD.match(body)
    if not m:
        return ParsedCompletion(False, reason="must start with <think>...</think> then \\boxed{")
    reasoning = m.group("reasoning")
    if not reasoning.strip():
        return ParsedCompletion(False, reason="empty reasoning")
    ans = extract_boxed(body)
    if ans is None:
        return ParsedCompletion(False, reason="unbalanced \\boxed{")
    tail = body[m.end() + len(ans) + 1:]
    if tail.strip():
        return ParsedCompletion(False, reason="text after \\boxed{}")
    return ParsedCompletion(True, answer=ans.strip(), reasoning=reasoning)


# =============================================================================
# Problems
# =============================================================================
@dataclass
class Problem:
    kind: str                       # "arith" | "countdown" | "gsm8k"
    question: str
    answer: str                     # gold number, or a reference expression for countdown
    solution: str = ""              # worked reasoning (SFT warm-up / synthetic text)
    difficulty: int = 0
    meta: Dict = field(default_factory=dict)

    def prompt(self) -> str:
        return build_prompt(self.question)

    def check(self, pred: Optional[str]) -> bool:
        if pred is None:
            return False
        if self.kind == "countdown":
            return verify_countdown(pred, self.meta["numbers"], self.meta["target"])
        return answers_match(pred, self.answer)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> "Problem":
        return Problem(**json.loads(s))


def reward(completion_text: str, problem: Problem, r_correct: float = 1.0, r_format: float = 0.1,
           r_none: float = 0.0, require_eos: bool = True) -> Tuple[float, ParsedCompletion, bool]:
    """Returns (reward, parsed, correct)."""
    p = parse_completion(completion_text, require_eos=require_eos)
    if not p.well_formed:
        return r_none, p, False
    ok = problem.check(p.answer)
    return (r_correct if ok else r_format), p, ok


def _fmt(x) -> str:
    """Exact number formatting: integers plain, terminating fractions as decimals, else a/b."""
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    d = x.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d == 1:
        s = f"{float(x):.10f}".rstrip("0").rstrip(".")
        if Fraction(s) == x:
            return s
    return f"{x.numerator}/{x.denominator}"


# ---- multi-step arithmetic ------------------------------------------------------------------
_ARITH_HI = {1: 20, 2: 50, 3: 100, 4: 500, 5: 1000}


def make_arith(rng: random.Random, difficulty: int = 2) -> Problem:
    """Left-associative chain ((a op b) op c) ... with difficulty+1 operations; exact integer result."""
    difficulty = min(max(int(difficulty), 1), 5)
    hi = _ARITH_HI[difficulty]
    v = rng.randint(2, hi)
    expr, steps = str(v), []
    for i in range(difficulty + 1):
        op = rng.choices(["+", "-", "×", "÷"], weights=[3, 3, 3, 2])[0]
        if op == "÷":
            divs = [d for d in range(2, 13) if v != 0 and v % d == 0 and abs(v) // d >= 1]
            if not divs:
                op = "+"
        if op == "+":
            b = rng.randint(1, hi)
            new = v + b
        elif op == "-":
            b = rng.randint(1, max(1, v)) if (difficulty <= 2 and v > 1) else rng.randint(1, hi)
            new = v - b
        elif op == "×":
            b = rng.randint(2, 12 if difficulty <= 3 else 25)
            new = v * b
        else:
            b = rng.choice(divs)
            new = v // b
        steps.append(f"{v} {op} {b} = {new}")
        expr = f"{expr} {op} {b}" if i == 0 else f"({expr}) {op} {b}"
        v = new
    return Problem("arith", f"Calculate {expr}.", str(v), "\n".join(steps), difficulty)


# ---- countdown ------------------------------------------------------------------------------
_CD_SIZE = {1: 3, 2: 3, 3: 4, 4: 4, 5: 5}
_CD_MAX_NUM = {1: 20, 2: 50, 3: 99, 4: 99, 5: 99}
_CD_MAX_TARGET = {1: 100, 2: 200, 3: 500, 4: 999, 5: 999}


def make_countdown(rng: random.Random, difficulty: int = 2) -> Problem:
    """Numbers + a target that is reachable (built from a random expression tree over a subset)."""
    difficulty = min(max(int(difficulty), 1), 5)
    n, hi, tmax = _CD_SIZE[difficulty], _CD_MAX_NUM[difficulty], _CD_MAX_TARGET[difficulty]
    while True:
        nums = [rng.randint(1, hi) for _ in range(n)]
        k = n if difficulty >= 3 else rng.randint(2, n)
        items = [(x, str(x)) for x in rng.sample(nums, k)]
        steps = []
        while len(items) > 1:
            (a, ea), (b, eb) = items.pop(rng.randrange(len(items))), items.pop(rng.randrange(len(items)))
            if a < b:
                (a, ea), (b, eb) = (b, eb), (a, ea)
            cands = [("+", a + b), ("*", a * b)]
            if a > b:
                cands.append(("-", a - b))
            if b > 1 and a % b == 0:
                cands.append(("/", a // b))
            op, r = rng.choice(cands)
            steps.append(f"{a} {op} {b} = {r}")
            items.append((r, f"({ea} {op} {eb})"))
        target, expr = items[0]
        if 1 <= target <= tmax and target not in nums and len(steps) >= 1:
            break
    if expr.startswith("(") and expr.endswith(")"):
        expr = expr[1:-1]
    q = (f"Using the numbers {', '.join(map(str, nums))}, create an expression that equals {target}. "
         f"You may use +, -, * and /, and each number at most once.")
    sol = "\n".join(steps) + f"\nSo {expr} = {target}."
    return Problem("countdown", q, expr, sol, difficulty, {"numbers": nums, "target": target})


_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div)


def eval_expression(s: str) -> Optional[Tuple[Fraction, List[int]]]:
    """Safely evaluate + - * / integer expressions (AST whitelist, never eval). Returns (value, numbers used)."""
    if s is None or len(s) > 200:
        return None
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-").strip()
    if not s or re.search(r"[^0-9+\-*/()\s]", s):
        return None
    try:
        tree = ast.parse(s, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            return None
        if isinstance(node, ast.Constant) and (type(node.value) is not int):
            return None
    used: List[int] = []

    def ev(node) -> Fraction:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            used.append(node.value)
            return Fraction(node.value)
        lhs, rhs = ev(node.left), ev(node.right)
        if isinstance(node.op, ast.Add):
            return lhs + rhs
        if isinstance(node.op, ast.Sub):
            return lhs - rhs
        if isinstance(node.op, ast.Mult):
            return lhs * rhs
        if rhs == 0:
            raise ZeroDivisionError
        return lhs / rhs

    try:
        return ev(tree), used
    except (ZeroDivisionError, RecursionError):
        return None


def verify_countdown(pred: str, numbers: List[int], target: int) -> bool:
    r = eval_expression(pred)
    if r is None:
        return False
    value, used = r
    return value == target and not (Counter(used) - Counter(numbers))


def generate_problems(kind: str, n: int, seed: int, difficulty: Optional[int] = None) -> List[Problem]:
    """Deterministic problem list. difficulty=None -> uniform over 1..5."""
    rng = random.Random(f"{kind}-{seed}")
    make = {"arith": make_arith, "countdown": make_countdown}[kind]
    return [make(rng, difficulty if difficulty is not None else rng.randint(1, 5)) for _ in range(n)]


# =============================================================================
# Synthetic pretraining documents (all arithmetic exact; verified in tests)
# =============================================================================
_NAMES = ["Ava", "Ben", "Chen", "Dina", "Eli", "Farah", "Gabe", "Hana", "Ivan", "Jia", "Kofi", "Lena",
          "Mateo", "Nia", "Omar", "Priya", "Quinn", "Rosa", "Sam", "Tara", "Uma", "Victor", "Wen", "Yusuf"]
_ITEMS = ["apples", "books", "marbles", "stickers", "pencils", "cookies", "stamps", "cards", "shells", "coins"]


def _word_problem(rng: random.Random) -> str:
    name, item = rng.choice(_NAMES), rng.choice(_ITEMS)
    t = rng.randrange(5)
    if t == 0:
        a, b = rng.randint(5, 90), rng.randint(2, 60)
        c = rng.randint(1, a + b)
        return (f"{name} has {a} {item}. {name} buys {b} more and then gives {c} to a friend. "
                f"How many {item} does {name} have now?\n{a} + {b} = {a + b}. {a + b} - {c} = {a + b - c}. "
                f"The answer is {a + b - c}.")
    if t == 1:
        a, b = rng.randint(3, 40), rng.randint(2, 15)
        c = rng.randint(1, a * b)
        return (f"A box holds {a} {item}. There are {b} boxes. If {c} {item} are removed, how many remain?\n"
                f"{a} × {b} = {a * b}. {a * b} - {c} = {a * b - c}. The answer is {a * b - c}.")
    if t == 2:
        a, b, c = rng.randint(8, 45), rng.randint(2, 10), rng.randint(2, 30)
        return (f"{name} earns ${a} per hour and works {b} hours a day for {c} days. How much does {name} earn?\n"
                f"{a} × {b} = {a * b} per day. {a * b} × {c} = {a * b * c}. The answer is ${a * b * c}.")
    if t == 3:
        a, d = rng.randint(5, 60), rng.randint(2, 30)
        return (f"{name} reads {a} pages per day. The book has {a * d} pages. How many days does it take to "
                f"finish the book?\n{a * d} ÷ {a} = {d}. The answer is {d}.")
    k, q = rng.randint(2, 12), rng.randint(2, 40)
    return (f"{k * q} {item} are shared equally among {k} friends. How many {item} does each friend get?\n"
            f"{k * q} ÷ {k} = {q}. The answer is {q}.")


def _facts(rng: random.Random) -> str:
    lines = []
    for _ in range(rng.randint(3, 8)):
        t = rng.randrange(4)
        a, b = rng.randint(10, 9999), rng.randint(10, 9999)
        if t == 0:
            lines.append(f"{a} + {b} = {a + b}")
        elif t == 1:
            a, b = max(a, b), min(a, b)
            lines.append(f"{a} - {b} = {a - b}")
        elif t == 2:
            a, b = rng.randint(11, 99), rng.randint(11, 99)
            t1, o1 = (b // 10) * 10, b % 10
            lines.append(f"{a} × {b} = {a} × {t1} + {a} × {o1} = {a * t1} + {a * o1} = {a * b}")
        else:
            b, q = rng.randint(2, 25), rng.randint(2, 400)
            lines.append(f"{b * q} ÷ {b} = {q}")
    return "\n".join(lines)


def _fraction_item(rng: random.Random) -> str:
    t = rng.randrange(3)
    if t == 0:
        dens = [2, 4, 5, 8, 10, 20, 25]
        x, y = Fraction(rng.randint(1, 9), rng.choice(dens)), Fraction(rng.randint(1, 9), rng.choice(dens))
        if x == y:
            y = y + Fraction(1, 10)
        big = x if x > y else y
        return (f"Which is larger, {x.numerator}/{x.denominator} or {y.numerator}/{y.denominator}? "
                f"{x.numerator}/{x.denominator} = {_fmt(x)} and {y.numerator}/{y.denominator} = {_fmt(y)}, "
                f"so {big.numerator}/{big.denominator} is larger.")
    if t == 1:
        g, a, b = rng.randint(2, 12), rng.randint(1, 12), rng.randint(2, 15)
        f = Fraction(a, b)
        a, b = f.numerator, f.denominator
        return (f"{a * g}/{b * g} simplifies to {a}/{b} because the numerator and denominator are both "
                f"divisible by {g}.")
    p = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80])
    n = rng.randint(1, 50) * 20
    return f"{p}% of {n} is {n} × {p} ÷ 100 = {_fmt(Fraction(n * p, 100))}."


def synthetic_pretrain_doc(rng: random.Random) -> str:
    parts = []
    for _ in range(rng.randint(4, 12)):
        k = rng.choices(["chain", "facts", "word", "countdown", "fraction"], weights=[3, 2, 3, 2, 2])[0]
        if k == "chain":
            p = make_arith(rng, rng.randint(1, 5))
            parts.append(f"{p.question}\n{p.solution}\nThe answer is {p.answer}.")
        elif k == "facts":
            parts.append(_facts(rng))
        elif k == "word":
            parts.append(_word_problem(rng))
        elif k == "countdown":
            p = make_countdown(rng, rng.randint(1, 4))
            nums = ", ".join(map(str, p.meta["numbers"]))
            parts.append(f"Numbers: {nums}. Target: {p.meta['target']}.\n{p.solution}")
        else:
            parts.append(_fraction_item(rng))
    return "\n\n".join(parts)


# =============================================================================
# SFT record parsers -> (question, reasoning, answer) or None
# =============================================================================
def parse_gsm8k(rec: Dict) -> Optional[Tuple[str, str, str]]:
    a = rec.get("answer", "")
    if "####" not in a:
        return None
    reasoning, final = a.rsplit("####", 1)
    final = final.strip().replace(",", "")
    reasoning = re.sub(r"<<[^>]*>>", "", reasoning).strip()
    if to_fraction(final) is None or not reasoning:
        return None
    return rec["question"].strip(), reasoning, final


def parse_metamath(rec: Dict, types: str = "gsm") -> Optional[Tuple[str, str, str]]:
    if types == "gsm" and not str(rec.get("type", "")).startswith("GSM"):
        return None
    resp = rec.get("response", "")
    if "The answer is" not in resp:
        return None
    reasoning, final = resp.rsplit("The answer is", 1)
    final = final.strip().lstrip(":").strip().rstrip(".").strip()
    reasoning = re.sub(r"\n?\s*####[^\n]*\s*$", "", reasoning.strip()).strip()
    if not reasoning or not final or (types == "gsm" and to_fraction(final) is None):
        return None
    if to_fraction(final) is not None:
        final = _fmt(to_fraction(final))
    return rec["query"].strip(), reasoning, final


_NUM = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.,])-?\d+(?:\.\d+)?")
_KEY = re.compile(r"\b(?:is|are|was|were|equals|equal to|be|becomes|gives|get|gets)\b|=")


def extract_final_number(text: str) -> Optional[str]:
    """
    Final numeric answer of a free-text solution. Scans sentences from the end; in the last sentence
    that contains a number, takes the first number after the last 'is/are/=/equals...' keyword
    (so '...rate is 1,134 Korean Won to 1 US Dollar.' -> 1134), else the sentence's last number.
    """
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]
    for sent in reversed(sentences):
        nums = list(_NUM.finditer(sent))
        if not nums:
            continue
        keys = list(_KEY.finditer(sent))
        if keys:
            after = [m for m in nums if m.start() >= keys[-1].end()]
            if after:
                return after[0].group().replace(",", "")
        return nums[-1].group().replace(",", "")
    return None


def parse_orca(rec: Dict) -> Optional[Tuple[str, str, str]]:
    ans = rec.get("answer", "").strip()
    final = extract_final_number(ans)
    if final is None or to_fraction(final) is None:
        return None
    return rec["question"].strip(), ans, _fmt(to_fraction(final))


# =============================================================================
# Contamination
# =============================================================================
def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class ContaminationFilter:
    """Flags text sharing any word n-gram (default 13) with the reference texts (GSM8K test questions)."""

    def __init__(self, reference_texts: Iterable[str], n: int = 13):
        self.n = n
        self.grams = set()
        for t in reference_texts:
            w = _words(t)
            self.grams.update(tuple(w[i:i + n]) for i in range(len(w) - n + 1))

    def hit(self, text: str) -> bool:
        w = _words(text)
        n = self.n
        return any(tuple(w[i:i + n]) in self.grams for i in range(len(w) - n + 1))
