"""
utils/hf_sync.py — Hugging Face Hub as the remote checkpoint store (private model repo).

Layout in the repo:  <run_name>/ckpt_latest.pt   <run_name>/latest.json   <run_name>/log.jsonl

* HFSync.upload_async(): rank 0 uploads in a background thread (training keeps running). Only one
  upload is in flight; the next save waits for it. The file is uploaded from a hard-link snapshot, so a
  newer checkpoint replacing ckpt_latest.pt mid-upload cannot corrupt what is being sent.
  Upload failures are logged, never fatal.
* HFSync.download(): fetch <run_name>/ckpt_latest.pt (returns None if the run does not exist yet).

CLI (e.g. in a notebook cell before torchrun, or to move checkpoints between Kaggle and Colab):
    python -m utils.hf_sync download --repo user/mini-deepseek-ckpts --run pretrain --out /kaggle/working/checkpoints
    python -m utils.hf_sync upload   --repo user/mini-deepseek-ckpts --run pretrain --file ckpts/pretrain/ckpt_latest.pt
    python -m utils.hf_sync list     --repo user/mini-deepseek-ckpts
Dataset transfer (Kaggle data notebook output -> Colab), private dataset repo, one-off ~5.4 GB:
    python -m utils.hf_sync push-data --repo user/mini-deepseek-data --dir /kaggle/input/<data-notebook>/data
    python -m utils.hf_sync pull-data --repo user/mini-deepseek-data --out /content/data
Token: $HF_TOKEN (Kaggle secret / Colab userdata), needs WRITE access for uploads.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from typing import Optional

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")      # one log line per upload instead of hundreds


class HFSync:
    def __init__(self, repo_id: str, run_name: str, token: Optional[str] = None, create: bool = True):
        from huggingface_hub import HfApi
        try:
            from huggingface_hub.utils import disable_progress_bars
            disable_progress_bars()
        except Exception:
            pass
        self.repo_id, self.run = repo_id, run_name
        self.token = token or os.environ.get("HF_TOKEN")
        self.api = HfApi(token=self.token)
        if create:
            self.api.create_repo(repo_id, private=True, exist_ok=True, repo_type="model")
        self._future = None
        self._snapshot: Optional[str] = None

    def remote(self, filename: str) -> str:
        return f"{self.run}/{filename}"

    def upload_async(self, local_path: str, filename: str, message: str = "") -> None:
        self.wait()
        snap = local_path + ".uploading"
        try:
            if os.path.exists(snap):
                os.remove(snap)
            os.link(local_path, snap)
        except OSError:
            shutil.copyfile(local_path, snap)
        self._snapshot = snap
        t0, size_gb = time.time(), os.path.getsize(snap) / 1e9
        self._future = self.api.upload_file(path_or_fileobj=snap, path_in_repo=self.remote(filename),
                                            repo_id=self.repo_id, repo_type="model",
                                            commit_message=message or f"{self.run}: {filename}",
                                            run_as_future=True)

        def _done(fut, name=self.remote(filename), msg=message):
            if fut.exception() is None:
                dt = time.time() - t0
                print(f"[hf_sync] uploaded {self.repo_id}/{name} ({size_gb:.2f} GB, {dt:.0f} s"
                      f"{', ' + msg if msg else ''})", flush=True)
        self._future.add_done_callback(_done)

    def upload_small(self, local_path: str, filename: str) -> None:
        """Synchronous upload for small files (latest.json, logs)."""
        try:
            self.api.upload_file(path_or_fileobj=local_path, path_in_repo=self.remote(filename),
                                 repo_id=self.repo_id, repo_type="model", commit_message=f"{self.run}: {filename}")
        except Exception as e:                                            # pragma: no cover
            print(f"[hf_sync] warning: upload of {filename} failed: {e}", flush=True)

    def wait(self) -> None:
        if self._future is not None:
            try:
                self._future.result()
            except Exception as e:                                        # pragma: no cover
                print(f"[hf_sync] warning: checkpoint upload failed: {e}", flush=True)
            self._future = None
        if self._snapshot and os.path.exists(self._snapshot):
            os.remove(self._snapshot)
        self._snapshot = None

    def download(self, filename: str, out_dir: str) -> Optional[str]:
        from huggingface_hub import hf_hub_download
        try:
            path = hf_hub_download(self.repo_id, self.remote(filename), repo_type="model",
                                   token=self.token, local_dir=os.path.join(out_dir, "_hf_download"))
        except Exception as e:
            print(f"[hf_sync] {self.repo_id}/{self.remote(filename)} not available ({type(e).__name__})", flush=True)
            return None
        os.makedirs(out_dir, exist_ok=True)
        dest = os.path.join(out_dir, filename)
        shutil.move(path, dest)
        shutil.rmtree(os.path.join(out_dir, "_hf_download"), ignore_errors=True)
        return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["download", "upload", "list", "push-data", "pull-data"])
    ap.add_argument("--dir", default=None, help="push-data: local data directory")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--run", default="pretrain")
    ap.add_argument("--out", default="./checkpoints", help="download: directory root (files go to <out>/<run>/)")
    ap.add_argument("--file", default=None, help="upload: local checkpoint path")
    ap.add_argument("--name", default="ckpt_latest.pt")
    a = ap.parse_args(argv)
    token = os.environ.get("HF_TOKEN")
    if a.action == "push-data":
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(a.repo, private=True, exist_ok=True, repo_type="dataset")
        api.upload_large_folder(repo_id=a.repo, folder_path=a.dir, repo_type="dataset")
        print(f"pushed {a.dir} -> datasets/{a.repo}")
        return
    if a.action == "pull-data":
        from huggingface_hub import snapshot_download
        p = snapshot_download(a.repo, repo_type="dataset", local_dir=a.out, token=token)
        print(f"pulled datasets/{a.repo} -> {p}")
        return
    if a.action == "list":
        from huggingface_hub import HfApi
        for f in sorted(HfApi(token=os.environ.get("HF_TOKEN")).list_repo_files(a.repo)):
            print(f)
        return
    sync = HFSync(a.repo, a.run, create=(a.action == "upload"))
    if a.action == "download":
        p = sync.download(a.name, os.path.join(a.out, a.run))
        print(p or "not found")
        sys.exit(0 if p else 1)
    sync.upload_async(a.file, a.name)
    sync.wait()
    print(f"uploaded {a.file} -> {a.repo}/{a.run}/{a.name}")


if __name__ == "__main__":
    main()
