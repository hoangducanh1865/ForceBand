"""Fetch the ForceBand release files that live in Git LFS onto Drive, outside the repo checkout.

The repo's data/ and checkpoints/ hold LFS pointers. This downloads the real files at a pinned upstream commit,
checks each one against the sha256 + size in its pointer, and writes:

  <datasets>/forceband_release/val/*.h5            7 held-out pretraining sessions  (README Tutorial 1)
  <datasets>/forceband_release/demos/*.hdf5        94 robot-demo sessions           (README Tutorial 2)
  <datasets>/forceband_release/splits/{val,calib,demo_val}.txt   same splits as data/splits, absolute paths
  <ckpt_dir>/emg2force_prevforce_dinov2.ckpt       released DINOv2 checkpoint

Re-running skips files that are already present and verified.
Usage: python colab/fetch_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
UPSTREAM = "Bottle101/ForceBand"
COMMIT = "4e02176"  # upstream main when this was set up
DRIVE = Path("/content/drive/MyDrive/it/fpt/work/data")


def pointer(path: Path) -> tuple[str, int]:
    kv = dict(line.split(" ", 1) for line in path.read_text().splitlines() if " " in line)
    return kv["oid"].removeprefix("sha256:"), int(kv["size"])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def fetch(rel: str, dst: Path) -> str:
    oid, size = pointer(REPO / rel)
    if dst.exists() and dst.stat().st_size == size and sha256(dst) == oid:
        return "ok"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    url = f"https://media.githubusercontent.com/media/{UPSTREAM}/{COMMIT}/{rel}"
    urllib.request.urlretrieve(url, tmp)
    if tmp.stat().st_size != size or sha256(tmp) != oid:
        tmp.unlink()
        raise SystemExit(f"checksum mismatch for {rel}")
    tmp.replace(dst)
    return "downloaded"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=Path, default=DRIVE / "datasets")
    ap.add_argument("--ckpt_dir", type=Path, default=DRIVE / "forceband" / "checkpoints")
    args = ap.parse_args()
    if str(args.datasets).startswith("/content/drive") and \
            subprocess.run(["findmnt", "/content/drive"], capture_output=True).returncode != 0:
        raise SystemExit("Google Drive is not mounted; refusing to write into /content/drive")

    rel_dst = args.datasets / "forceband_release"
    lfs = [p.relative_to(REPO).as_posix() for p in sorted((REPO / "data").rglob("*")) if p.suffix in (".h5", ".hdf5")]
    for i, rel in enumerate(lfs):
        dst = rel_dst / Path(rel).relative_to("data")
        print(f"[{i + 1}/{len(lfs)}] {rel}: {fetch(rel, dst)}", flush=True)
    ck = "checkpoints/emg2force_prevforce_dinov2.ckpt"
    print(f"{ck}: {fetch(ck, args.ckpt_dir / Path(ck).name)}", flush=True)

    # splits with absolute paths (scripts/_common.read_split accepts absolute lines)
    (rel_dst / "splits").mkdir(parents=True, exist_ok=True)
    for split in sorted((REPO / "data" / "splits").glob("*.txt")):
        lines = [str(rel_dst / Path(l.strip()).relative_to("data")) for l in split.read_text().splitlines() if l.strip()]
        missing = [l for l in lines if not Path(l).exists()]
        if missing:
            raise SystemExit(f"{split.name}: {len(missing)} files missing, e.g. {missing[0]}")
        (rel_dst / "splits" / split.name).write_text("\n".join(lines) + "\n")
        print(f"split {split.name}: {len(lines)} sessions", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
