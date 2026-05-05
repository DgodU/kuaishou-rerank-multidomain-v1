#!/usr/bin/env bash
set -euo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
conda activate kuaishou-rerank-multidomain
python -m pip install --upgrade pip
python -m pip install -r /root/autodl-tmp/kuaishou-rerank-multidomain/requirements.txt
