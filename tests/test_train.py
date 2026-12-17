"""
tests/test_train.py — end-to-end checks of the training stack on the offline smoke dataset (tiny model, CPU ok).

    python tests/test_train.py
    python -m pytest tests/test_train.py -q

Covers: CLI/config parsing, WSD schedule, checkpoint rotation + atomic files + hard-linked latest,
BIT-IDENTICAL pretraining resume (uninterrupted run == stop at step 3 + --resume), ablation variants
(dense / aux_loss / no MTP / Muon), SFT from a pretraining checkpoint, GRPO math (advantages, clip-higher,
k3 KL, global token normalisation), GRPO update + skip + resume paths, evaluate.py, and the HF Hub sync
(against an in-memory fake Hub: upload on save, --resume_from_hf, init_from=hf:<run>).
"""

from __future__ import annotations

import concurrent.futures
import glob
import json
import os
import random
import shutil
import sys
import tempfile
import time
import traceback

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import GRPOConfig, ModelConfig, PretrainConfig  # noqa: E402
from rl.grpo import Curriculum, aggregate, group_advantages, grpo_token_loss, zero_variance_groups  # noqa: E402
from utils.checkpoint import CheckpointManager  # noqa: E402
from utils.optim import newton_schulz5  # noqa: E402
from utils.runtime import apply_overrides, parse_config  # noqa: E402
from utils.schedule import wsd_multiplier  # noqa: E402

_CACHE = {}


def smoke_data() -> str:
    if "data" not in _CACHE:
        import data_prep
        d = tempfile.mkdtemp(prefix="mds_train_data_")
        data_prep.main(["--smoke", "--out_dir", d])
        _CACHE["data"] = d
    return _CACHE["data"]


def common(ckpt_dir: str):
    return ["--data_dir", smoke_data(), "--ckpt_dir", ckpt_dir, "--precision", "fp32", "--wandb_mode", "disabled",
            "--model_preset", "tiny", "--no-compile", "--time_budget_hours", "0"]


PRE = ["--seq_len", "64", "--micro_batch_size", "4", "--grad_accum_steps", "2", "--total_tokens", "0",
       "--warmup_steps", "2", "--log_every", "1", "--eval_every", "100", "--eval_batches", "2", "--lr", "3e-3"]


def pretrain(ckpt_dir, *extra) -> dict:
    import train_pretrain
    train_pretrain.main(common(ckpt_dir) + PRE + list(extra))
    return torch.load(os.path.join(ckpt_dir, _run(extra), "ckpt_latest.pt"), map_location="cpu", weights_only=False)


def _run(extra) -> str:
    extra = list(extra)
    return extra[extra.index("--run_name") + 1] if "--run_name" in extra else "pretrain"


def pretrained_ckpt_dir() -> str:
    if "pre" not in _CACHE:
        d = tempfile.mkdtemp(prefix="mds_ck_")
        pretrain(d, "--total_steps", "6", "--ckpt_every", "3")
        _CACHE["pre"] = d
    return _CACHE["pre"]


# =============================================================================
# Config / schedule / checkpoint basics
# =============================================================================
def test_parse_config_and_overrides():
    c = parse_config(GRPOConfig, ["--lr", "1e-5", "--no-dynamic_sampling", "--betas", "0.9,0.99",
                                  "--hf_repo", "none", "--total_steps", "7"])
    assert c.lr == 1e-5 and c.dynamic_sampling is False and c.betas == (0.9, 0.99)
    assert c.hf_repo is None and c.total_steps == 7 and c.compile is False
    m = apply_overrides(ModelConfig(), "ffn_type=dense,use_mtp=False,top_k=2,bias_update_speed=0.01")
    assert m.ffn_type == "dense" and m.use_mtp is False and m.top_k == 2 and m.bias_update_speed == 0.01
    try:
        apply_overrides(ModelConfig(), "not_a_field=1")
        raise AssertionError("unknown override accepted")
    except ValueError:
        pass


def test_wsd_schedule_shape():
    T, W = 1000, 100
    vals = [wsd_multiplier(s, T, W, 0.15, 0.1, "1-sqrt") for s in range(T + 1)]
    assert abs(vals[0] - 0.01) < 1e-9 and vals[W - 1] == 1.0
    assert all(v == 1.0 for v in vals[W:850])                      # stable plateau
    assert all(a >= b for a, b in zip(vals[850:], vals[851:]))      # monotone decay
    assert abs(vals[T] - 0.1) < 1e-9


def test_checkpoint_manager_rotation_and_latest():
    d = tempfile.mkdtemp()
    cm = CheckpointManager(d, "run", keep_last=2)
    for step in (1, 2, 3, 4):
        cm.save({"step": step, "tokens_seen": step * 10, "payload": torch.full((4,), float(step))})
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(d, "run", "ckpt_step*.pt")))
    assert files == ["ckpt_step0000003.pt", "ckpt_step0000004.pt"]
    st = cm.load()
    assert st["step"] == 4 and torch.equal(st["payload"], torch.full((4,), 4.0))
    assert os.stat(cm.latest_path).st_ino == os.stat(os.path.join(d, "run", "ckpt_step0000004.pt")).st_ino
    assert json.load(open(os.path.join(d, "run", "latest.json")))["step"] == 4
    assert not glob.glob(os.path.join(d, "run", "*.tmp"))


# =============================================================================
# Pretraining: bit-identical resume + variants
# =============================================================================
def test_pretrain_resume_is_bit_identical():
    a, b = tempfile.mkdtemp(), tempfile.mkdtemp()
    sa = pretrain(a, "--total_steps", "6", "--ckpt_every", "100")
    pretrain(b, "--total_steps", "6", "--ckpt_every", "100", "--stop_after_steps", "3")
    mid = torch.load(os.path.join(b, "pretrain", "ckpt_latest.pt"), map_location="cpu", weights_only=False)
    assert mid["step"] == 3
    sb = pretrain(b, "--total_steps", "6", "--ckpt_every", "100", "--resume")
    assert sb["step"] == sa["step"] == 6 and sb["tokens_seen"] == sa["tokens_seen"]
    for k, v in sa["model_state_dict"].items():
        assert torch.equal(v, sb["model_state_dict"][k]), f"model tensor differs after resume: {k}"
    assert any(k.endswith("expert_bias") and v.abs().sum() > 0 for k, v in sb["model_state_dict"].items())
    oa, ob = sa["optimizer_state_dict"]["state"], sb["optimizer_state_dict"]["state"]
    for pid in oa:
        for k in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(oa[pid][k], ob[pid][k]), f"optimizer state differs: {pid}.{k}"
    assert sa["scheduler_state_dict"] == sb["scheduler_state_dict"]


def test_pretrain_ablation_variants_and_muon():
    for name, extra in (("dense", ["--model", "ffn_type=dense"]), ("auxloss", ["--model", "balance_mode=aux_loss"]),
                        ("nomtp", ["--model", "use_mtp=False"]), ("muon", ["--optimizer", "muon"])):
        d = tempfile.mkdtemp()
        st = pretrain(d, "--run_name", name, "--total_steps", "3", "--ckpt_every", "100", *extra)
        rows = [json.loads(line) for line in open(os.path.join(d, name, "log.jsonl"))]
        losses = [r["train/loss"] for r in rows if "train/loss" in r]
        assert losses and all(l == l and l < 20 for l in losses), (name, losses)
        cfg = ModelConfig.from_dict(st["config"])
        if name == "dense":
            assert cfg.ffn_type == "dense" and not any("router" in k for k in st["model_state_dict"])
        if name == "auxloss":
            assert all(v.abs().sum() == 0 for k, v in st["model_state_dict"].items() if k.endswith("expert_bias"))
        if name == "nomtp":
            assert not any(k.startswith("mtp.") for k in st["model_state_dict"])
        if name == "muon":
            assert any("momentum_buffer" in s for s in st["optimizer_state_dict"]["state"].values())


def test_newton_schulz_orthogonalises():
    torch.manual_seed(0)
    for shape in ((64, 32), (32, 64), (4, 48, 24)):
        O = newton_schulz5(torch.randn(*shape))
        sv = torch.linalg.svdvals(O)
        assert sv.min() > 0.5 and sv.max() < 1.3, (shape, sv.min(), sv.max())


# =============================================================================
# SFT
# =============================================================================
def test_sft_from_pretrain_checkpoint():
    import train_sft
    d = pretrained_ckpt_dir()
    train_sft.main(common(d) + ["--init_from", "pretrain", "--total_steps", "3", "--warmup_steps", "1",
                                "--micro_batch_size", "4", "--grad_accum_steps", "1", "--seq_len", "256",
                                "--log_every", "1", "--eval_every", "3", "--eval_batches", "2",
                                "--gen_eval_problems", "3", "--gen_max_new_tokens", "8", "--ckpt_every", "3"])
    st = torch.load(os.path.join(d, "sft", "ckpt_latest.pt"), map_location="cpu", weights_only=False)
    assert st["step"] == 3 and not ModelConfig.from_dict(st["config"]).use_mtp
    assert not any(k.startswith("mtp.") for k in st["model_state_dict"])
    pre = torch.load(os.path.join(d, "pretrain", "ckpt_latest.pt"), map_location="cpu", weights_only=False)
    for k, v in st["model_state_dict"].items():
        if k.endswith("expert_bias"):
            assert torch.equal(v, pre["model_state_dict"][k]), "expert_bias must stay frozen during SFT"
    rows = [json.loads(line) for line in open(os.path.join(d, "sft", "log.jsonl"))]
    assert any("eval/gsm8k_acc" in r for r in rows) and any("val/sft_loss" in r for r in rows)


# =============================================================================
# GRPO math
# =============================================================================
def test_group_advantages_and_dynamic_sampling():
    r = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.1, 0.1])
    a = group_advantages(r, 4)
    assert torch.allclose(a[:4], torch.tensor([0.75, -0.25, -0.25, -0.25])) and torch.all(a[4:] == 0)
    s = group_advantages(r, 4, std_normalize=True)
    assert torch.allclose(s[:4].std(unbiased=False), torch.tensor(1.0), atol=1e-4) and torch.all(s[4:] == 0)
    assert zero_variance_groups(r, 4).tolist() == [False, True]


def test_grpo_loss_clip_higher_and_kl():
    B, T = 2, 3
    mask = torch.ones(B, T)
    old = torch.zeros(B, T)
    # ratio = 1: loss = -A per token
    l, st = grpo_token_loss(torch.zeros(B, T), old, torch.tensor([1.0, -1.0]), mask)
    assert torch.allclose(l, torch.tensor([[-1.0] * 3, [1.0] * 3])) and st["clip_frac"] == 0
    # A > 0 and ratio above 1 + eps_high: clipped -> no gradient
    new = torch.full((1, T), 0.5, requires_grad=True)                # ratio e^0.5 = 1.65 > 1.28
    l, st = grpo_token_loss(new, torch.zeros(1, T), torch.tensor([1.0]), torch.ones(1, T))
    l.sum().backward()
    assert torch.all(new.grad == 0) and st["clip_frac"] == 1
    assert torch.allclose(l, torch.full((1, T), -1.28))              # uses eps_high = 0.28, not 0.2
    # A < 0 and ratio below 1 - eps_low: clipped -> no gradient
    new = torch.full((1, T), -0.5, requires_grad=True)
    l, _ = grpo_token_loss(new, torch.zeros(1, T), torch.tensor([-1.0]), torch.ones(1, T))
    l.sum().backward()
    assert torch.all(new.grad == 0) and torch.allclose(l, torch.full((1, T), 0.8))
    # k3 KL: zero when equal, positive otherwise
    z = torch.zeros(1, T)
    l0, s0 = grpo_token_loss(z, z, torch.tensor([0.0]), torch.ones(1, T), ref_lp=z, beta=0.1)
    l1, s1 = grpo_token_loss(z, z, torch.tensor([0.0]), torch.ones(1, T), ref_lp=z - 1.0, beta=0.1)
    assert s0["kl"] == 0 and s1["kl"] > 0 and torch.allclose(s1["kl"], torch.tensor(torch.e ** -1 + 1 - 1))
    # masked tokens contribute nothing
    l, _ = grpo_token_loss(torch.zeros(1, T), z, torch.tensor([1.0]), torch.tensor([[1.0, 0.0, 0.0]]))
    assert l[0, 1:].abs().sum() == 0


def test_global_token_normalisation_matches_single_process():
    """Two 'ranks' with different token counts: sum of (rank loss / world) == global token mean."""
    torch.manual_seed(0)
    lt = [torch.rand(3, 5), torch.rand(2, 5)]
    mk = [torch.ones(3, 5), torch.tensor([[1.0] * 5, [1.0, 1, 0, 0, 0]])]
    lt = [a * m for a, m in zip(lt, mk)]
    total = sum(float(m.sum()) for m in mk)
    per_rank = [aggregate(a, m, "token", total, world_size=2) for a, m in zip(lt, mk)]
    ddp_avg = sum(per_rank) / 2
    want = sum(a.sum() for a in lt) / total
    assert torch.allclose(ddp_avg, want)


def test_curriculum_prefers_informative_levels():
    c = Curriculum("countdown:1.0", enabled=True)
    for (k, d) in c.p:
        c.p[(k, d)] = {1: 1.0, 2: 0.95, 3: 0.5, 4: 0.05, 5: 0.0}[d]
    rng = random.Random(0)
    counts = {d: 0 for d in range(1, 6)}
    for _ in range(4000):
        counts[c.sample(rng)[1]] += 1
    assert counts[3] > 2 * max(counts[1], counts[5])
    c2 = Curriculum("countdown:1.0")
    c2.load_state_dict(c.state_dict())
    assert c2.p == c.p


# =============================================================================
# GRPO loop + evaluate
# =============================================================================
GRPO_ARGS = ["--prompts_per_step", "3", "--group_size", "4", "--max_new_tokens", "16", "--max_prompt_len", "120",
             "--grpo_micro_batch", "4", "--eval_every", "100", "--ckpt_every", "2", "--beta_kl", "0.02",
             "--lr", "1e-3", "--warmup_steps", "0", "--no-mask_truncated"]


def _sft_dir() -> str:
    d = pretrained_ckpt_dir()
    if not os.path.exists(os.path.join(d, "sft", "ckpt_latest.pt")):
        test_sft_from_pretrain_checkpoint()
    return d


def test_grpo_updates_policy_and_resumes():
    import train_grpo
    d = _sft_dir()
    os.environ["GRPO_DEBUG_RANDOM_REWARD"] = "1"
    try:
        run = ["--run_name", "grpo_t", "--init_from", "sft"]
        train_grpo.main(common(d) + run + GRPO_ARGS + ["--total_steps", "2"])
        st2 = torch.load(os.path.join(d, "grpo_t", "ckpt_latest.pt"), map_location="cpu", weights_only=False)
        sft = torch.load(os.path.join(d, "sft", "ckpt_latest.pt"), map_location="cpu", weights_only=False)
        changed = sum(not torch.equal(v, sft["model_state_dict"][k]) for k, v in st2["model_state_dict"].items())
        assert changed > 0, "GRPO did not update the policy"
        assert "curriculum" in st2["extra"]
        train_grpo.main(common(d) + run + GRPO_ARGS + ["--total_steps", "3", "--resume"])
        st3 = torch.load(os.path.join(d, "grpo_t", "ckpt_latest.pt"), map_location="cpu", weights_only=False)
        assert st3["step"] == 3
        rows = [json.loads(line) for line in open(os.path.join(d, "grpo_t", "log.jsonl"))]
        assert any("train/loss" in r or "train/skipped" in r for r in rows)
    finally:
        os.environ.pop("GRPO_DEBUG_RANDOM_REWARD", None)


def test_evaluate_script():
    import evaluate
    d = _sft_dir()
    out = evaluate.main(["--ckpt", "sft", "--ckpt_dir", d, "--data_dir", smoke_data(), "--limit", "4",
                         "--max_new_tokens", "8", "--val_loss", "--val_batches", "2", "--precision", "fp32"])
    assert "eval/arith_acc" in out and "val/fineweb_edu_loss" in out
    assert os.path.exists(os.path.join(d, "sft", "eval_sft.json"))


# =============================================================================
# HF Hub sync (fake in-memory Hub)
# =============================================================================
class _FakeHub:
    def __init__(self):
        self.root = tempfile.mkdtemp(prefix="fakehub_")
        self.uploads = []

    def api_cls(self):
        hub = self

        class FakeApi:
            def __init__(self, token=None):
                pass

            def create_repo(self, repo_id, private=True, exist_ok=True, repo_type="model"):
                os.makedirs(os.path.join(hub.root, repo_id), exist_ok=True)

            def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type="model", commit_message="",
                            run_as_future=False):
                dst = os.path.join(hub.root, repo_id, path_in_repo)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(path_or_fileobj, dst)
                hub.uploads.append(path_in_repo)
                if run_as_future:
                    f = concurrent.futures.Future()
                    f.set_result(None)
                    return f

        return FakeApi

    def download(self, repo_id, filename, repo_type="model", token=None, local_dir=None):
        src = os.path.join(self.root, repo_id, filename)
        if not os.path.exists(src):
            raise FileNotFoundError(src)
        dst = os.path.join(local_dir, filename)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        return dst


def test_hf_sync_upload_resume_and_init():
    import huggingface_hub
    hub = _FakeHub()
    orig = (huggingface_hub.HfApi, huggingface_hub.hf_hub_download)
    huggingface_hub.HfApi, huggingface_hub.hf_hub_download = hub.api_cls(), hub.download
    try:
        repo = "me/ckpts"
        a = tempfile.mkdtemp()
        pretrain(a, "--total_steps", "2", "--ckpt_every", "1", "--hf_repo", repo)
        assert "pretrain/ckpt_latest.pt" in hub.uploads and "pretrain/log.jsonl" in hub.uploads
        assert not glob.glob(os.path.join(a, "pretrain", "*.uploading")), "snapshot not cleaned up"
        # new 'session' on an empty disk resumes from the Hub
        b = tempfile.mkdtemp()
        st = pretrain(b, "--total_steps", "3", "--ckpt_every", "1", "--hf_repo", repo, "--resume_from_hf")
        assert st["step"] == 3
        rows = [json.loads(line) for line in open(os.path.join(b, "pretrain", "log.jsonl"))]
        assert rows[0]["step"] == 3, "should have resumed at step 2 and logged step 3 first"
        # init_from=hf:<run> for the next stage
        from utils.checkpoint import resolve_init
        c = tempfile.mkdtemp()
        p = resolve_init("hf:pretrain", c, repo)
        assert torch.load(p, map_location="cpu", weights_only=False)["step"] == 3
    finally:
        huggingface_hub.HfApi, huggingface_hub.hf_hub_download = orig


# =============================================================================
if __name__ == "__main__":
    print("=" * 80)
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS  {name:<56s} {time.time() - t0:6.2f}s", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {name}", flush=True)
            traceback.print_exc()
    print("=" * 80)
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
