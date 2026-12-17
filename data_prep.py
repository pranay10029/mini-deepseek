"""
data_prep.py — Step 3: tokenizer, pretraining shards, SFT data and evaluation sets.

Run on a Kaggle CPU notebook (Internet ON; no GPU quota used). Optional: add HF_TOKEN as a Kaggle secret
and export it (higher Hub rate limits). Then "Save Version" and attach the output as a dataset.

    !python data_prep.py --out_dir /kaggle/working/data                     # all stages, ~1-2 h
    !python data_prep.py --out_dir /kaggle/working/data --stages sft,tasks  # (re)run selected stages
    python  data_prep.py --smoke --out_dir /tmp/smoke                       # offline end-to-end test

Stages (each records itself in manifest.json and is skipped on re-runs unless --force)
------
tokenizer : byte-level BPE, vocab 16384, single-digit pre-split, 6 special tokens (ids 0..5); trained on
            a ~1 GB sample streamed in memory (70/20/10 mix); fertility report per source.
pretrain  : 2.5B tokens = fineweb_edu 70% / finemath 20% / synthetic arithmetic 10%, interleaved by
            token deficit; documents end with <|endoftext|>; 10M val tokens per source in separate files;
            uint16 train shards of 100M tokens.
sft       : GSM8K train (x2), MetaMathQA (GSM types), Orca-Math-200k, + synthetic arithmetic & countdown
            worked solutions; 13-gram contamination filter vs GSM8K test; prompt-masked token index.
tasks     : fixed evaluation sets (arith & countdown x 5 difficulty levels, GSM8K test 1319).

Disk guardrail (/kaggle/working is capped at 20 GB)
--------------
* Documents are STREAMED from the Hub (no raw-text download), tokenized in batches and written into a
  single in-RAM 100M-token uint16 buffer (200 MB) that is flushed as one shard -> raw text never hits disk.
* HF caches are redirected to /tmp (outside /kaggle/working).
* Pre-flight: projected output (train + val + SFT) must fit --max_out_gb (default 18) and free space.
* After every shard flush the output directory size is re-checked; the run aborts before the cap.
* Shards are written to *.tmp and atomically renamed, so a killed session never leaves a corrupt shard.
"""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import os
import random
import shutil
import signal
import sys
import time
from typing import Callable, Dict, Iterator, List, Optional

os.environ.setdefault("HF_HOME", "/tmp/hf_home")                # keep HF caches out of /kaggle/working
os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf_home/datasets")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")    # pyarrow buffers go back to the OS when freed

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.tasks import (SPECIAL_TOKENS, ContaminationFilter, Problem, build_completion,  # noqa: E402
                        build_prompt, generate_problems, parse_gsm8k, parse_metamath, parse_orca,
                        special_ids, synthetic_pretrain_doc, _word_problem)

T0 = time.time()
faulthandler.enable(all_threads=True)          # segfault / abort -> Python traceback instead of silence


def _mem() -> str:
    """'rss X GB | avail Y GB' from /proc (Linux); empty elsewhere."""
    try:
        rss = next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmRSS")) / 1e6
        avail = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 1e6
        return f" | rss {rss:.2f} GB | avail {avail:.1f} GB"
    except Exception:
        return ""


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.0f}s] {msg}{_mem()}", flush=True)


def release_memory() -> None:
    """Return freed memory to the OS (Python GC, pyarrow pool, glibc heap). Cheap; called periodically."""
    import gc
    gc.collect()
    try:
        import pyarrow
        pyarrow.default_memory_pool().release_unused()
    except Exception:
        pass
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _on_term(signum, _frame):
    log(f"received signal {signum} -> exiting (re-run the same command; finished stages are skipped)")
    sys.exit(128 + signum)


for _sig in (signal.SIGTERM, signal.SIGHUP):
    try:
        signal.signal(_sig, _on_term)
    except (ValueError, OSError):
        pass


# =============================================================================
# Manifest
# =============================================================================
def load_manifest(out_dir: str) -> Dict:
    p = os.path.join(out_dir, "manifest.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def save_manifest(out_dir: str, man: Dict) -> None:
    p = os.path.join(out_dir, "manifest.json")
    with open(p + ".tmp", "w") as f:
        json.dump(man, f, indent=2)
    os.replace(p + ".tmp", p)


def dir_size_gb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total / 1e9


# =============================================================================
# Sources
# =============================================================================
HF_PRETRAIN = {
    "fineweb_edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
    "finemath": ("HuggingFaceTB/finemath", "finemath-4plus", "train", "text"),
}
HF_SFT = {
    "gsm8k": ("openai/gsm8k", "main", "train"),
    "metamath": ("meta-math/MetaMathQA", None, "train"),
    "orca_math": ("microsoft/orca-math-word-problems-200k", None, "train"),
}
HF_GSM8K_TEST = ("openai/gsm8k", "main", "test")


def hf_stream(path: str, name: Optional[str], split: str, seed: Optional[int], token: Optional[str],
              max_retries: int = 8, buffer_size: int = 10_000) -> Iterator[Dict]:
    """
    Streaming records with retries. Progress is checkpointed via IterableDataset.state_dict() every 1000
    records; after a network error the stream resumes from that state (a few hundred records may repeat
    or, with shuffling, the shuffle buffer may be lost — negligible at this scale).
    """
    from datasets import load_dataset
    state, retries, since = None, 0, 0
    while True:
        ds = load_dataset(path, name=name, split=split, streaming=True, token=token)
        if seed is not None:
            ds = ds.shuffle(seed=seed, buffer_size=buffer_size)
        if state is not None:
            try:
                ds.load_state_dict(state)
            except Exception as e:                                    # pragma: no cover
                log(f"  warning: could not restore stream state ({e}); restarting {path}")
        try:
            for rec in ds:
                yield rec
                since += 1
                if since % 1000 == 0:
                    try:
                        state = ds.state_dict()
                    except Exception:
                        state = None
            return
        except Exception as e:                                        # network hiccup
            retries += 1
            if retries > max_retries:
                raise
            wait = min(120, 2 ** retries)
            log(f"  stream error on {path} ({type(e).__name__}: {str(e)[:120]}); retry {retries} in {wait}s")
            time.sleep(wait)


# ---- offline smoke sources (exercise the same code paths, no network) -------------------------
_SMOKE_WORDS = ("the of and to in a is that for it as was with be by on not he this are or his from at "
                "which but have an they you were her she there been one all we their has would when who "
                "will more no if out so said what up its about into than them can only other new some "
                "could time these two may then do first any my now such like our over man me even most "
                "made after also did many before must through back years where much your way well down "
                "should because each just those people how too little state good very make world still "
                "own see men work long get here between both life being under never day same another "
                "know while last might us great old year off come since against go came right used take "
                "three learning science history energy water system number students cells").split()


def smoke_web_doc(rng: random.Random) -> str:
    sents = []
    for _ in range(rng.randint(3, 12)):
        w = [rng.choice(_SMOKE_WORDS) for _ in range(rng.randint(5, 18))]
        if rng.random() < 0.3:
            w.insert(rng.randrange(len(w)), str(rng.randint(1, 2030)))
        sents.append(" ".join(w).capitalize() + ".")
    return " ".join(sents)


def smoke_math_doc(rng: random.Random) -> str:
    a, b = rng.randint(2, 50), rng.randint(2, 50)
    return (f"Let $x = {a}$. Then $2x + {b} = {2 * a + b}$. We compute \\frac{{{a}}}{{{b}}} and note that "
            f"{a} \\times {b} = {a * b}. " + smoke_web_doc(rng))


def smoke_sft_records(source: str, n: int, seed: int) -> Iterator[Dict]:
    rng = random.Random(f"smoke-{source}-{seed}")
    for _ in range(n):
        text = _word_problem(rng)
        q, sol = text.split("\n", 1)
        ans = sol.rsplit("The answer is", 1)[1].strip(" .$")
        body = sol.rsplit("The answer is", 1)[0].strip()
        if source == "gsm8k":
            yield {"question": q, "answer": f"{body} <<1+1=2>>\n#### {ans}"}
        elif source == "metamath":
            yield {"query": q, "response": f"{body}\n#### {ans}\nThe answer is: {ans}",
                   "type": rng.choice(["GSM_Rephrased", "GSM_AnsAug", "MATH_AnsAug"]), "original_question": q}
        else:
            yield {"question": q, "answer": f"{body} Therefore, the answer is {ans}."}


# =============================================================================
# Tokenizer
# =============================================================================
def build_and_train_tokenizer(texts, vocab_size: int):
    """texts: an iterator of strings, or a list of text-file paths (read by the Rust trainer itself)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),              # every digit its own pre-token
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIAL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    if isinstance(texts, list):
        tok.train(texts, trainer=trainer)
    else:
        tok.train_from_iterator(texts, trainer=trainer)
    special_ids(tok)                                                # asserts ids 0..5
    return tok


def fertility(tok, texts: List[str]) -> Dict[str, float]:
    n_tok = sum(len(e.ids) for e in tok.encode_batch(texts))
    n_words = sum(len(t.split()) for t in texts)
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    return {"tokens_per_word": n_tok / max(1, n_words), "bytes_per_token": n_bytes / max(1, n_tok),
            "docs": len(texts)}


# =============================================================================
# Writers
# =============================================================================
class ShardWriter:
    """Fills one pre-allocated uint16 buffer and flushes it as a shard (atomic rename)."""

    def __init__(self, out_dir: str, prefix: str, shard_tokens: int, on_flush: Optional[Callable] = None):
        self.out_dir, self.prefix, self.cap = out_dir, prefix, shard_tokens
        self.buf = np.empty(shard_tokens, dtype=np.uint16)
        self.n, self.shards, self.on_flush = 0, [], on_flush

    def write(self, arr: np.ndarray) -> None:
        i = 0
        while i < len(arr):
            take = min(self.cap - self.n, len(arr) - i)
            self.buf[self.n:self.n + take] = arr[i:i + take]
            self.n += take
            i += take
            if self.n == self.cap:
                self.flush()

    def flush(self) -> None:
        if self.n == 0:
            return
        name = f"{self.prefix}_{len(self.shards):05d}.bin" if self.cap < 10 ** 12 else f"{self.prefix}.bin"
        path = os.path.join(self.out_dir, name)
        self.buf[:self.n].tofile(path + ".tmp")
        os.replace(path + ".tmp", path)
        self.shards.append({"file": name, "tokens": int(self.n)})
        self.n = 0
        if self.on_flush:
            self.on_flush()


class AppendWriter:
    """Single growing uint16 file (val splits, SFT tokens)."""

    def __init__(self, path: str):
        self.path, self.tokens = path, 0
        self.f = open(path + ".tmp", "wb")

    def write(self, arr: np.ndarray) -> None:
        self.f.write(np.ascontiguousarray(arr, dtype=np.uint16).tobytes())
        self.tokens += len(arr)

    def close(self) -> Dict:
        self.f.close()
        os.replace(self.path + ".tmp", self.path)
        return {"file": os.path.basename(self.path), "tokens": int(self.tokens)}


def encode_docs(tok, texts: List[str], eos_id: int) -> List[np.ndarray]:
    return [np.asarray(e.ids + [eos_id], dtype=np.uint16) for e in tok.encode_batch(texts)]


# =============================================================================
# Stages
# =============================================================================
class Prep:
    def __init__(self, args):
        self.a = args
        os.makedirs(args.out_dir, exist_ok=True)
        self.man = load_manifest(args.out_dir)
        self.token = os.environ.get("HF_TOKEN") or None
        self.mix = {k: float(v) for k, v in (kv.split(":") for kv in args.mix.split(","))}
        assert abs(sum(self.mix.values()) - 1.0) < 1e-6, self.mix
        self._tok = None

    # ---- source iterators -------------------------------------------------------------------
    def texts(self, source: str, seed: int) -> Iterator[str]:
        if source == "synthetic":
            rng = random.Random(f"synthetic-{seed}")
            while True:
                yield synthetic_pretrain_doc(rng)
        if self.a.smoke:
            rng = random.Random(f"{source}-{seed}")
            gen = smoke_web_doc if source == "fineweb_edu" else smoke_math_doc
            while True:
                yield gen(rng)
        path, name, split, field = HF_PRETRAIN[source]
        if source == "fineweb_edu":
            name = self.a.fineweb_config
        elif source == "finemath":
            name = self.a.finemath_config
        for rec in hf_stream(path, name, split, seed, self.token, buffer_size=self.a.shuffle_buffer):
            t = rec.get(field)
            if t and len(t) >= self.a.min_doc_chars:
                yield t

    def sft_records(self, source: str) -> Iterator[Dict]:
        if self.a.smoke:
            yield from smoke_sft_records(source, self.a.smoke_sft_records, 0)
            if source == "gsm8k":       # plant a contaminated example (verbatim copy of a smoke test question)
                yield from smoke_sft_records("gsm8k", 1, seed=999)
            return
        path, name, split = HF_SFT[source]
        yield from hf_stream(path, name, split, None, self.token)

    def gsm8k_test(self) -> List[Dict]:
        if self.a.smoke:
            return list(smoke_sft_records("gsm8k", 20, seed=999))
        path, name, split = HF_GSM8K_TEST
        return list(hf_stream(path, name, split, None, self.token))

    @property
    def tok(self):
        if self._tok is None:
            from data.tasks import load_tokenizer
            self._tok = load_tokenizer(os.path.join(self.a.out_dir, "tokenizer.json"))
        return self._tok

    def done(self, stage: str) -> bool:
        if self.man.get(stage, {}).get("done") and not self.a.force:
            log(f"stage '{stage}' already done (use --force to redo)")
            return True
        return False

    # ---- 1. tokenizer --------------------------------------------------------------------------
    def stage_tokenizer(self) -> None:
        if self.done("tokenizer"):
            return
        a = self.a
        budget = {s: int(a.tok_train_bytes * w) for s, w in self.mix.items()}
        heldout: Dict[str, List[str]] = {s: [] for s in self.mix}
        log(f"tokenizer: training BPE vocab={a.vocab_size} on ~{a.tok_train_bytes / 1e6:.0f} MB "
            f"({', '.join(f'{s} {b / 1e6:.0f} MB' for s, b in budget.items())})")

        # 1) stream the sample to plain-text files on local scratch (NOT /kaggle/working), closing each
        #    network stream before the next; 2) train BPE from the files (no live streams during training)
        tmp = os.path.join(a.tmp_dir, "tok_sample")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp, exist_ok=True)
        files = []
        for src in self.mix:
            got, it = 0, self.texts(src, seed=a.seed + 101)
            path_txt = os.path.join(tmp, f"{src}.txt")
            with open(path_txt, "w", encoding="utf-8") as fh:
                for t in it:
                    if got >= budget[src]:
                        heldout[src].append(t)                  # next docs = held-out fertility sample
                        if len(heldout[src]) >= a.fertility_docs:
                            break
                        continue
                    got += len(t.encode("utf-8"))
                    fh.write(t.replace("\x00", " ") + "\n")
            if hasattr(it, "close"):
                it.close()
            del it
            files.append(path_txt)
            release_memory()
            log(f"  tokenizer sample: {src} {got / 1e6:.1f} MB -> {path_txt}")
        log("  training BPE from the sample files ...")
        tok = build_and_train_tokenizer(files, a.vocab_size)
        shutil.rmtree(tmp, ignore_errors=True)
        path = os.path.join(a.out_dir, "tokenizer.json")
        tok.save(path)
        sha = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
        fert = {s: fertility(tok, docs) for s, docs in heldout.items() if docs}
        digits = tok.encode("2026 is 12345").tokens
        log(f"  saved tokenizer.json (sha {sha}); '2026 is 12345' -> {digits}")
        for s, f in fert.items():
            log(f"  fertility {s:<12s}: {f['tokens_per_word']:.3f} tokens/word, {f['bytes_per_token']:.2f} bytes/token")
        self.man["tokenizer"] = {"done": True, "file": "tokenizer.json", "sha256_16": sha,
                                 "vocab_size": tok.get_vocab_size(), "special_tokens": SPECIAL_TOKENS,
                                 "fertility": fert, "train_bytes": a.tok_train_bytes}
        save_manifest(a.out_dir, self.man)
        self._tok = tok

    # ---- 2. pretraining shards -----------------------------------------------------------------
    def stage_pretrain(self) -> None:
        if self.done("pretrain"):
            return
        a, tok = self.a, self.tok
        eos = special_ids(tok).eos
        targets = {s: int(a.tokens * w) for s, w in self.mix.items()}
        val_target = int(a.val_tokens)
        # ---- disk guardrail: pre-flight ----
        need_gb = (sum(targets.values()) + val_target * len(targets)) * 2 / 1e9 + a.sft_reserve_gb
        already = dir_size_gb(a.out_dir)
        free_gb = shutil.disk_usage(a.out_dir).free / 1e9
        log(f"pretrain: target {a.tokens / 1e9:.2f}B tokens {dict((s, f'{t / 1e9:.3f}B') for s, t in targets.items())}"
            f" + {val_target / 1e6:.0f}M val/source | projected output {need_gb:.1f} GB "
            f"(cap {a.max_out_gb} GB, free {free_gb:.1f} GB)")
        if already + need_gb > a.max_out_gb:
            raise SystemExit(f"ABORT: projected {already + need_gb:.1f} GB exceeds --max_out_gb {a.max_out_gb}")
        if need_gb > free_gb - 1.0:
            raise SystemExit(f"ABORT: projected {need_gb:.1f} GB but only {free_gb:.1f} GB free")

        def check_disk():
            used = dir_size_gb(a.out_dir)
            if used > a.max_out_gb:
                raise SystemExit(f"ABORT: output dir reached {used:.2f} GB > --max_out_gb {a.max_out_gb}")

        train = ShardWriter(a.out_dir, "train", int(a.shard_tokens), on_flush=check_disk)
        vals = {s: AppendWriter(os.path.join(a.out_dir, f"val_{s}.bin")) for s in targets}
        written = {s: 0 for s in targets}
        docs = {s: 0 for s in targets}
        streams = {s: self.texts(s, seed=a.seed) for s in targets}
        active = set(targets)
        t_start, last_log = time.time(), 0.0
        while active:
            s = max(active, key=lambda k: (targets[k] - written[k]) / max(1, targets[k]))
            batch = []
            for _ in range(a.batch_docs):
                try:
                    batch.append(next(streams[s]))
                except StopIteration:
                    log(f"  WARNING: source {s} exhausted at {written[s] / 1e9:.3f}B tokens")
                    active.discard(s)
                    break
            if not batch:
                continue
            docs[s] += len(batch)
            arr = np.concatenate(encode_docs(tok, batch, eos))
            need_val = val_target - vals[s].tokens
            if need_val > 0:
                vals[s].write(arr[:need_val])
                arr = arr[need_val:]
            take = min(len(arr), targets[s] - written[s])
            if take > 0:
                train.write(arr[:take])
                written[s] += take
            if written[s] >= targets[s]:
                active.discard(s)
            now = time.time()
            if now - last_log > a.log_every_s or not active:
                release_memory()
                last_log = now
                tot, el = sum(written.values()), now - t_start
                done_all = tot + sum(v.tokens for v in vals.values())          # val tokens are work too
                todo_all = sum(targets.values()) + val_target * len(targets)
                rate = done_all / max(el, 1e-9)
                eta = f"{(todo_all - done_all) / rate / 60:6.1f} min" if rate > 0 else "   --"
                log(f"  {tot / 1e9:6.3f}B / {sum(targets.values()) / 1e9:.2f}B tokens | {rate / 1e6:5.2f}M tok/s | "
                    f"ETA {eta} | " + " ".join(f"{k}={v / 1e9:.3f}B" for k, v in written.items())
                    + f" | out {dir_size_gb(a.out_dir):.2f} GB")
        train.flush()
        val_meta = {s: w.close() for s, w in vals.items()}
        self.man["pretrain"] = {
            "done": True, "dtype": "uint16", "eos_id": eos, "mix": self.mix,
            "train_shards": train.shards, "train_tokens": int(sum(x["tokens"] for x in train.shards)),
            "per_source_tokens": written, "per_source_docs": docs, "val": val_meta,
            "shard_tokens": int(a.shard_tokens), "seed": a.seed,
        }
        save_manifest(a.out_dir, self.man)
        log(f"pretrain: done, {len(train.shards)} shards, {self.man['pretrain']['train_tokens'] / 1e9:.3f}B tokens, "
            f"out dir {dir_size_gb(a.out_dir):.2f} GB")

    # ---- 3. SFT ------------------------------------------------------------------------------------
    def stage_sft(self) -> None:
        if self.done("sft"):
            return
        a, tok = self.a, self.tok
        test = self.gsm8k_test()
        filt = ContaminationFilter([r["question"] for r in test], n=13)
        log(f"sft: contamination filter built from {len(test)} GSM8K test questions (13-grams: {len(filt.grams)})")
        writers = {sp: AppendWriter(os.path.join(a.out_dir, f"sft_{sp}.bin")) for sp in ("train", "val")}
        index = {sp: [] for sp in writers}
        stats: Dict[str, Dict[str, int]] = {}
        split_rng = random.Random(f"sft-split-{a.seed}")
        samples = []

        def flush(buf: List):
            if not buf:
                return
            P = tok.encode_batch([build_prompt(q) for _, q, _, _, _ in buf])
            C = tok.encode_batch([build_completion(r, ans) for _, _, r, ans, _ in buf])
            for (src, q, r, ans, rep), p, c in zip(buf, P, C):
                n = len(p.ids) + len(c.ids)
                if n > a.sft_max_len:
                    stats[src]["too_long"] += 1
                    continue
                # split chosen ONCE per unique example, so repeated copies never straddle train/val
                sp = "val" if split_rng.random() < a.sft_val_frac else "train"
                w = writers[sp]
                ids = np.asarray(p.ids + c.ids, dtype=np.uint16)
                for _ in range(1 if sp == "val" else rep):
                    index[sp].append((w.tokens, n, len(p.ids)))
                    w.write(ids)
                stats[src]["kept"] += 1
                if len(samples) < 50:
                    samples.append({"source": src, "prompt": build_prompt(q), "completion": build_completion(r, ans)})
            buf.clear()

        def run(source: str, records, parser, repeat: int = 1):
            st = stats.setdefault(source, {"seen": 0, "parsed": 0, "contaminated": 0, "too_long": 0, "kept": 0,
                                           "repeat": repeat})
            buf = []
            for rec in records:
                st["seen"] += 1
                parsed = parser(rec)
                if parsed is None:
                    continue
                st["parsed"] += 1
                q, r, ans = parsed
                if filt.hit(q) or filt.hit(r):
                    st["contaminated"] += 1
                    continue
                buf.append((source, q, r, ans, repeat))
                if len(buf) >= 2048:
                    flush(buf)
            flush(buf)
            log(f"  {source:<16s} seen {st['seen']:>7d} parsed {st['parsed']:>7d} contaminated {st['contaminated']:>4d} "
                f"too_long {st['too_long']:>5d} kept {st['kept']:>7d}")

        run("gsm8k", self.sft_records("gsm8k"), parse_gsm8k, repeat=a.gsm8k_repeat)
        run("metamath", self.sft_records("metamath"), lambda r: parse_metamath(r, a.metamath_types))
        run("orca_math", self.sft_records("orca_math"), parse_orca)
        for kind in ("arith", "countdown"):
            probs = generate_problems(kind, a.sft_synthetic, seed=a.seed + 777)
            run(f"synthetic_{kind}", ((p.question, p.solution, p.answer) for p in probs), lambda x: x)

        meta = {}
        for sp, w in writers.items():
            info = w.close()
            idx_file = f"sft_{sp}_index.npy"
            np.save(os.path.join(a.out_dir, idx_file), np.asarray(index[sp], dtype=np.int64).reshape(-1, 3))
            meta[sp] = {"tokens_file": info["file"], "tokens": info["tokens"], "index_file": idx_file,
                        "examples": len(index[sp])}
        with open(os.path.join(a.out_dir, "sft_samples.jsonl"), "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")
        self.man["sft"] = {"done": True, **meta, "stats": stats, "max_len": a.sft_max_len,
                           "gsm8k_repeat": a.gsm8k_repeat, "metamath_types": a.metamath_types}
        save_manifest(a.out_dir, self.man)
        log(f"sft: train {meta['train']['examples']} examples / {meta['train']['tokens'] / 1e6:.1f}M tokens, "
            f"val {meta['val']['examples']}")

    # ---- 4. evaluation sets --------------------------------------------------------------------------
    def stage_tasks(self) -> None:
        if self.done("tasks"):
            return
        a = self.a
        files = {}
        for kind in ("arith", "countdown"):
            name = f"eval_{kind}.jsonl"
            with open(os.path.join(a.out_dir, name), "w") as f:
                for d in range(1, 6):
                    for p in generate_problems(kind, a.eval_per_level, seed=90_000 + d, difficulty=d):
                        f.write(p.to_json() + "\n")
            files[kind] = {"file": name, "problems": 5 * a.eval_per_level}
        n = 0
        with open(os.path.join(a.out_dir, "eval_gsm8k.jsonl"), "w") as f:
            for rec in self.gsm8k_test():
                parsed = parse_gsm8k(rec)
                if parsed:
                    q, r, ans = parsed
                    f.write(Problem("gsm8k", q, ans, r).to_json() + "\n")
                    n += 1
        files["gsm8k"] = {"file": "eval_gsm8k.jsonl", "problems": n}
        self.man["tasks"] = {"done": True, "eval": files,
                             "note": "GRPO training problems are generated on the fly with seeds disjoint "
                                     "from the eval seeds (90001-90005)."}
        save_manifest(a.out_dir, self.man)
        log(f"tasks: eval sets {', '.join(f'{k}={v['problems']}' for k, v in files.items())}")


# =============================================================================
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_out = "/kaggle/working/data" if os.path.isdir("/kaggle/working") else "./data"
    ap.add_argument("--out_dir", default=default_out)
    ap.add_argument("--stages", default="tokenizer,pretrain,sft,tasks")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    # tokenizer
    ap.add_argument("--vocab_size", type=int, default=16384)
    ap.add_argument("--tok_train_bytes", type=float, default=1e9)
    ap.add_argument("--fertility_docs", type=int, default=300)
    # pretraining
    ap.add_argument("--tokens", type=float, default=2.5e9)
    ap.add_argument("--mix", default="fineweb_edu:0.7,finemath:0.2,synthetic:0.1")
    ap.add_argument("--val_tokens", type=float, default=10e6, help="per source")
    ap.add_argument("--shard_tokens", type=float, default=100e6)
    ap.add_argument("--batch_docs", type=int, default=512)
    ap.add_argument("--min_doc_chars", type=int, default=200)
    ap.add_argument("--fineweb_config", default="sample-10BT")
    ap.add_argument("--finemath_config", default="finemath-4plus")
    ap.add_argument("--max_out_gb", type=float, default=18.0)
    ap.add_argument("--shuffle_buffer", type=int, default=2_000, help="HF streaming shuffle buffer (docs)")
    ap.add_argument("--tmp_dir", default="/tmp/mds_prep", help="scratch space (outside /kaggle/working)")
    ap.add_argument("--sft_reserve_gb", type=float, default=1.0)
    ap.add_argument("--log_every_s", type=float, default=30.0)
    # sft
    ap.add_argument("--sft_max_len", type=int, default=1024)
    ap.add_argument("--sft_val_frac", type=float, default=0.02)
    ap.add_argument("--gsm8k_repeat", type=int, default=2)
    ap.add_argument("--metamath_types", choices=["gsm", "all"], default="gsm")
    ap.add_argument("--sft_synthetic", type=int, default=40_000, help="per kind (arith, countdown)")
    # tasks
    ap.add_argument("--eval_per_level", type=int, default=200)
    # smoke
    ap.add_argument("--smoke", action="store_true", help="offline tiny run (no network) for tests")
    ap.add_argument("--smoke_sft_records", type=int, default=300)
    pre, _ = ap.parse_known_args(argv)
    if pre.smoke:   # smoke presets are DEFAULTS only: explicit CLI flags still win
        ap.set_defaults(vocab_size=1024, tok_train_bytes=2e6, tokens=3e6, val_tokens=1e5, shard_tokens=1e6,
                        batch_docs=64, sft_synthetic=200, eval_per_level=5, log_every_s=1e9, min_doc_chars=0,
                        fertility_docs=20, max_out_gb=1.0, sft_reserve_gb=0.01)
    return ap.parse_args(argv)


def main(argv=None) -> Dict:
    a = parse_args(argv)
    log(f"data_prep | out_dir={a.out_dir} | stages={a.stages}{' | SMOKE' if a.smoke else ''}")
    prep = Prep(a)
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    for s in stages:
        getattr(prep, f"stage_{s}")()
    log(f"all done | output {dir_size_gb(a.out_dir):.2f} GB in {a.out_dir}")
    log("DATA_PREP_FINISHED_OK")
    return prep.man


if __name__ == "__main__":
    main()
