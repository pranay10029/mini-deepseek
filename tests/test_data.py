"""
tests/test_data.py — Step 3 verification (fully offline: builds a tiny dataset with `data_prep.py --smoke`).

    python tests/test_data.py
    python -m pytest tests/test_data.py -q
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import tempfile
import time
import traceback
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import data_prep  # noqa: E402
from data.loader import IGNORE_INDEX, PretrainLoader, SFTLoader, read_manifest, val_loaders  # noqa: E402
from data.tasks import (EOS, SPECIAL_TOKENS, ContaminationFilter, Problem, answers_match,  # noqa: E402
                        eval_expression, extract_boxed, extract_final_number, generate_problems,
                        load_tokenizer, make_arith, make_countdown, parse_completion, parse_gsm8k,
                        parse_metamath, parse_orca, reward, special_ids, synthetic_pretrain_doc,
                        to_fraction, verify_countdown)

_SMOKE = {}


def smoke_dir() -> str:
    """Build the offline smoke dataset once per process."""
    if "dir" not in _SMOKE:
        d = tempfile.mkdtemp(prefix="mds_smoke_")
        data_prep.main(["--smoke", "--out_dir", d])
        _SMOKE["dir"] = d
    return _SMOKE["dir"]


def tok():
    return load_tokenizer(os.path.join(smoke_dir(), "tokenizer.json"))


# =============================================================================
# Tokenizer
# =============================================================================
def test_tokenizer_single_digits_and_specials():
    t = tok()
    ids = special_ids(t)
    assert [ids.eos, ids.pad, ids.user, ids.assistant, ids.think_open, ids.think_close] == list(range(6))
    rng = random.Random(0)
    for _ in range(200):
        num = str(rng.randint(0, 10 ** rng.randint(1, 12)))
        for ctx in (num, f" {num}", f"x={num}.", f"${num},"):
            digit_tokens = [tk for tk in t.encode(ctx).tokens if any(c.isdigit() for c in tk)]
            assert all(len(tk) == 1 for tk in digit_tokens), (ctx, t.encode(ctx).tokens)
            assert "".join(digit_tokens) == num
    enc = t.encode("<|user|>hi\n<|assistant|><think>a</think>\n\\boxed{1}<|endoftext|>").ids
    for sid in (ids.user, ids.assistant, ids.think_open, ids.think_close, ids.eos):
        assert enc.count(sid) == 1


def test_tokenizer_lossless_roundtrip():
    t = tok()
    samples = ["Hello, world!", "  leading spaces\tand tabs\n\nnewlines ", "naïve café — 東京 🚀 ½ × ÷ −",
               "def f(x):\n    return x**2  # code", "\\frac{1}{2} + \\sqrt{3}", "", "1,234,567.89",
               "".join(chr(random.Random(1).randint(32, 0x2FFF)) for _ in range(300))]
    for s in samples:
        assert t.decode(t.encode(s).ids, skip_special_tokens=False) == s, repr(s)


# =============================================================================
# Pretraining shards + loader
# =============================================================================
def test_manifest_shards_and_mix():
    d = smoke_dir()
    man = read_manifest(d)
    pre = man["pretrain"]
    total = 0
    vocab = man["tokenizer"]["vocab_size"]
    for sh in pre["train_shards"]:
        arr = np.fromfile(os.path.join(d, sh["file"]), dtype=np.uint16)
        assert len(arr) == sh["tokens"]
        assert arr.max() < vocab
        total += len(arr)
    assert total == pre["train_tokens"]
    for s, w in pre["mix"].items():
        assert abs(pre["per_source_tokens"][s] / total - w) < 1e-6, s
    for s, v in pre["val"].items():
        arr = np.fromfile(os.path.join(d, v["file"]), dtype=np.uint16)
        assert len(arr) == v["tokens"] and (arr == pre["eos_id"]).sum() > 0
    assert not [f for f in os.listdir(d) if f.endswith(".tmp")], "leftover temp files"


def test_pretrain_loader_deterministic_disjoint_and_complete():
    d = smoke_dir()
    kw = dict(seq_len=64, micro_batch=4, grad_accum=2, world_size=2, seed=7)
    a0, b0 = PretrainLoader(d, rank=0, **kw), PretrainLoader(d, rank=0, **kw)
    a1 = PretrainLoader(d, rank=1, **kw)
    # same (step, micro, rank) -> same batch, even from a fresh loader (stateless resume)
    for step, micro in ((0, 0), (5, 1), (123, 0)):
        xa, ya = a0.get_batch(step, micro)
        xb, yb = b0.get_batch(step, micro)
        assert np.array_equal(xa.numpy(), xb.numpy()) and np.array_equal(ya.numpy(), yb.numpy())
        assert np.array_equal(xa[:, 1:].numpy(), ya[:, :-1].numpy())        # y is x shifted by one
        assert set(a0.block_ids(step, micro)).isdisjoint(a1.block_ids(step, micro))
    # one full epoch visits every block exactly once (across ranks / micro-steps)
    n, per_step = a0.n_blocks, 2 * 2 * 4
    seen = []
    for step in range(n // per_step):
        for micro in range(2):
            seen += a0.block_ids(step, micro) + a1.block_ids(step, micro)
    assert len(seen) == len(set(seen)) == (n // per_step) * per_step
    # next epoch is a different permutation
    e1 = a0._perm_for(1).copy()
    assert not np.array_equal(a0._perm_for(0), e1)


def test_val_loaders():
    vl = val_loaders(smoke_dir(), seq_len=64, micro_batch=4)
    assert set(vl) == {"fineweb_edu", "finemath", "synthetic"}
    for name, loader in vl.items():
        batches = list(loader.batches(3))
        assert len(batches) == 3 and batches[0][0].shape == (4, 64)
        again = list(loader.batches(3))
        assert all(np.array_equal(x.numpy(), y.numpy()) for (x, _), (y, _) in zip(batches, again))


# =============================================================================
# SFT
# =============================================================================
def test_sft_loader_masks():
    d, t = smoke_dir(), tok()
    ids = special_ids(t)
    L = SFTLoader(d, "train", micro_batch=8, grad_accum=1, pad_id=ids.pad, seed=3)
    for step in range(5):
        x, y = L.get_batch(step, 0)
        assert x.shape == y.shape
        for r in range(x.shape[0]):
            lab = y[r][y[r] != IGNORE_INDEX].tolist()
            assert lab[0] == ids.think_open, "loss must start at <think>"
            assert lab[-1] == ids.eos, "loss must end at <|endoftext|>"
            assert lab.count(ids.think_close) == 1
            assert x[r, 0].item() == ids.user
            prompt = x[r][: (y[r] != IGNORE_INDEX).nonzero()[0].item() + 1].tolist()
            assert prompt[-1] == ids.assistant                         # target <think> follows <|assistant|>
            text = t.decode(lab, skip_special_tokens=False)
            assert parse_completion(text).well_formed, text


def test_sft_no_train_val_overlap_and_repeats():
    d = smoke_dir()
    man = read_manifest(d)["sft"]

    def seqs(split):
        ids = np.fromfile(os.path.join(d, man[split]["tokens_file"]), dtype=np.uint16)
        idx = np.load(os.path.join(d, man[split]["index_file"]))
        return [ids[s:s + n].tobytes() for s, n, _ in idx]

    tr, va = seqs("train"), seqs("val")
    assert set(tr).isdisjoint(set(va)), "an example appears in both SFT train and val"
    assert len(va) > 0 and man["stats"]["gsm8k"]["repeat"] == 2


def test_contamination_filter():
    test_qs = ["Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes "
               "muffins for her friends every day with four."]
    f = ContaminationFilter(test_qs, n=13)
    assert f.hit("Q: " + test_qs[0] + " extra words")
    assert not f.hit("Janet's ducks lay 16 eggs per day. She sells them all at the market.")
    # the smoke build planted one verbatim GSM8K-test question into the GSM8K-train stream
    stats = read_manifest(smoke_dir())["sft"]["stats"]["gsm8k"]
    assert stats["contaminated"] >= 1


# =============================================================================
# Parsers
# =============================================================================
def test_record_parsers():
    g = {"question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
                     "How many clips did Natalia sell altogether in April and May?",
         "answer": "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips "
                   "altogether in April and May.\n#### 72"}
    q, r, a = parse_gsm8k(g)
    assert a == "72" and "<<" not in r and "####" not in r
    m = {"query": "q?", "response": "Step one.\nStep two.\n#### 91\nThe answer is: 91", "type": "GSM_Rephrased"}
    q, r, a = parse_metamath(m)
    assert a == "91" and "####" not in r and r.endswith("Step two.")
    assert parse_metamath({**m, "type": "MATH_AnsAug"}) is None
    assert parse_metamath({**m, "type": "MATH_AnsAug"}, types="all") is not None
    cases = {
        "Therefore, the exchange rate is 1,134 Korean Won to 1 US Dollar.": "1134",
        "First 3 + 4 = 7. Therefore, the value of A is 59.": "59",
        "It takes 2 trains. So the trip lasts 3.5 hours.": "3.5",
        "The total is 12 apples and 3 pears, so there are 15 fruits": "15",
        "No numbers here.": None,
    }
    for text, want in cases.items():
        assert extract_final_number(text) == want, (text, extract_final_number(text))
    assert parse_orca({"question": "q", "answer": "No numbers here."}) is None


def test_answers_match_and_boxed():
    yes = [("1,000", "1000"), ("$12", "12"), ("0.5", "1/2"), ("\\frac{1}{2}", "0.5"), ("-3", "-3.0"),
           ("25%", "25"), ("−7", "-7"), ("\\dfrac{3}{4}", "0.75"), ("12.", "12"), ("(5)", "5")]
    no = [("0.33", "1/3"), ("12", "13"), ("", "0"), (None, "1"), ("1/0", "1")]
    for p, g in yes:
        assert answers_match(p, g), (p, g)
    for p, g in no:
        assert not answers_match(p, g), (p, g)
    assert extract_boxed("a \\boxed{\\frac{1}{2}} b") == "\\frac{1}{2}"
    assert extract_boxed("\\boxed{1} then \\boxed{2}") == "2"
    assert extract_boxed("\\boxed{unbalanced") is None
    assert to_fraction("1,234.5") == Fraction(12345, 10)


def test_parse_completion_and_reward():
    p = Problem("arith", "Calculate 2 + 3.", "5")
    good = "<think>2 + 3 = 5</think>\n\\boxed{5}<|endoftext|>"
    cases = [
        (good, 1.0),
        ("<think>2 + 3 = 6</think>\n\\boxed{6}<|endoftext|>", 0.1),            # format ok, wrong
        ("<think>2 + 3 = 5</think>\n\\boxed{5}", 0.0),                          # truncated (no EOS)
        ("<think></think>\n\\boxed{5}<|endoftext|>", 0.0),                       # empty reasoning
        ("\\boxed{5}<|endoftext|>", 0.0),                                        # no think
        ("<think>a</think>\\boxed{5} extra<|endoftext|>", 0.0),                  # trailing text
        ("<think>a</think>\\boxed{4}\\boxed{5}<|endoftext|>", 0.0),              # two boxes
        ("<think>a<think>b</think>\\boxed{5}<|endoftext|>", 0.0),                # nested think
        ("<think>a</think>\\boxed{5}<|endoftext|><|pad|><|pad|>", 1.0),         # padding after EOS ok
        ("<think>a</think>\\boxed{5}<|endoftext|>junk after eos", 1.0),          # ignored after EOS
        ("<think>a <|user|> b</think>\\boxed{5}<|endoftext|>", 0.0),             # role token
    ]
    for text, want in cases:
        got, _, _ = reward(text, p)
        assert got == want, (text, got, want)


# =============================================================================
# Generators
# =============================================================================
def test_arith_generator_gold_and_steps_are_exact():
    for d in range(1, 6):
        for p in generate_problems("arith", 200, seed=11, difficulty=d):
            expr = p.question[len("Calculate "):-1]
            val, _ = eval_expression(expr)
            assert val == Fraction(int(p.answer)), (p.question, p.answer, val)
            for line in p.solution.split("\n"):
                lhs, rhs = line.split(" = ")
                assert _eval_plain(lhs) == int(rhs), line
            assert len(p.solution.split("\n")) == d + 1


def test_countdown_generator_and_verifier():
    for d in range(1, 6):
        for p in generate_problems("countdown", 200, seed=12, difficulty=d):
            nums, target = p.meta["numbers"], p.meta["target"]
            assert verify_countdown(p.answer, nums, target), p
            assert target not in nums and 1 <= target <= 999
            assert p.check(p.answer)
    nums, target = [25, 3, 7], 82
    assert verify_countdown("25*3+7", nums, target) and verify_countdown("(25 × 3) + 7", nums, target)
    bad = ["25*3*3+7-63", "82", "__import__('os').system('ls')", "2**6+18", "25*3+7.0", "1e2-18",
           "-(-82)", "25*3+7; 1", "a+b", "(" * 300, "25/0+82", "", None, "25*3+7 if 1 else 0"]
    for b in bad:
        assert not verify_countdown(b, nums, target), b
    assert generate_problems("countdown", 5, seed=1) == generate_problems("countdown", 5, seed=1)
    assert generate_problems("arith", 5, seed=1) != generate_problems("arith", 5, seed=2)


_CHAIN = re.compile(r"[-\d.\s+*/()\u00d7\u00f7]+(?:=[-\d.\s+*/()\u00d7\u00f7]+)+")


def _eval_plain(expr: str) -> Fraction:
    # test-only evaluator for generator output (numbers, + - × ÷, standard precedence)
    py = re.sub(r"\d+(?:\.\d+)?", lambda m: f"Fraction('{m.group()}')", expr.replace("×", "*").replace("÷", "/"))
    return eval(py, {"__builtins__": {}, "Fraction": Fraction})  # noqa: S307


def test_synthetic_pretraining_text_is_arithmetically_correct():
    rng = random.Random(5)
    n_checked = 0
    for _ in range(300):
        doc = synthetic_pretrain_doc(rng)
        for line in re.split(r"\n|\.\s+", doc):                         # sentences (decimals have no space)
            for m in _CHAIN.finditer(line.replace("$", "")):
                parts = [s.strip().rstrip(".").strip() for s in m.group().split("=")]
                if any(not re.search(r"\d", s) for s in parts):
                    continue
                vals = [_eval_plain(s) for s in parts]
                assert all(v == vals[0] for v in vals), (line, parts, vals)
                n_checked += 1
    assert n_checked > 3000, n_checked


def test_eval_sets_load_and_gold_verifies():
    d = smoke_dir()
    tasks = read_manifest(d)["tasks"]["eval"]
    for kind, meta in tasks.items():
        with open(os.path.join(d, meta["file"])) as f:
            probs = [Problem.from_json(line) for line in f]
        assert len(probs) == meta["problems"] > 0
        assert all(p.check(p.answer) for p in probs), kind


def test_disk_guardrail_aborts():
    d = tempfile.mkdtemp(prefix="mds_guard_")
    try:
        data_prep.main(["--smoke", "--out_dir", d, "--max_out_gb", "1e-6", "--stages", "tokenizer,pretrain"])
        raise AssertionError("expected the disk guardrail to abort")
    except SystemExit as e:
        assert "ABORT" in str(e)
    assert not [f for f in os.listdir(d) if f.startswith("train_")]


# =============================================================================
if __name__ == "__main__":
    print("=" * 80)
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS  {name:<60s} {time.time() - t0:6.2f}s")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print("=" * 80)
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
