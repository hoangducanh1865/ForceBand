"""Kaggle "Save Version" job: ForceBand README Tutorial 2 (calibration) on a Kaggle GPU.

Clones hoangducanh1865/ForceBand at a pinned commit, installs the pinned libraries on top of Kaggle's own torch,
fetches the LFS release data (sha256-checked), runs `colab/run_forceband.sh calib`, and leaves the results in
/kaggle/working/results (downloaded afterwards with `kaggle kernels output`).
Data and code go to /kaggle/tmp so the saved output stays small.
"""

import os
import subprocess
import sys

COMMIT = os.environ.get("FB_COMMIT", "COMMIT_PLACEHOLDER")
REPO = "https://github.com/hoangducanh1865/ForceBand.git"
CODE, DATA, OUT = "/kaggle/tmp/ForceBand", "/kaggle/tmp/fbdata", "/kaggle/working/results"


def sh(cmd: str, **env):
    print(f"\n$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, env={**os.environ, **env})


sh("nvidia-smi -L; python -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, torch.cuda.is_available())'")
sh(f"mkdir -p /kaggle/tmp && rm -rf {CODE} && git clone -q {REPO} {CODE} && cd {CODE} && git checkout -q {COMMIT} && git log --oneline -1",
   GIT_LFS_SKIP_SMUDGE="1")
# Kaggle's preinstalled CUDA torch is kept (the cu128 wheel needs a newer driver than Kaggle may have);
# everything else follows colab/requirements.txt.
sh(f"grep -vE '^(torch==|--extra-index-url)' {CODE}/colab/requirements.txt > /kaggle/tmp/req.txt && "
   f"pip install -q -r /kaggle/tmp/req.txt && pip install -q --no-deps -e {CODE}")
sh("python -c 'import torch, timm, pytorch_lightning as pl; print(\"torch\", torch.__version__, \"| timm\", timm.__version__, \"| pl\", pl.__version__)'")
sh(f"python {CODE}/colab/fetch_data.py --datasets {DATA}/datasets --ckpt_dir {DATA}/forceband/checkpoints")
sh(f"bash {CODE}/colab/run_forceband.sh calib", CODE=CODE, DATA=DATA, OUT=OUT, NUM_WORKERS="2")
# drop the big Lightning checkpoints from the saved output; keep the clean calibrated checkpoint + metrics
sh(f"find {OUT}/finetune_logs -name '*.ckpt' ! -name 'emg2force_finetuned.ckpt' -delete; du -sh {OUT}; find {OUT} -name '*.csv'")
print("DONE", flush=True)
sys.exit(0)
