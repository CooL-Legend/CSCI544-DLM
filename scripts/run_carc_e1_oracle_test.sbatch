#!/bin/bash
#SBATCH --job-name=e1-oracle-500
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=a40:1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=results/slurm/e1-oracle-%j.out
#SBATCH --error=results/slurm/e1-oracle-%j.err

# Adapted from notebooks/gsm8k/E1_Oracle_At_K_Colab.ipynb on adi-e2:
# https://github.com/CooL-Legend/CSCI544-DLM/blob/d8a2ef208ea124dbe31bd6635e711bdd97f51c71/notebooks/gsm8k/E1_Oracle_At_K_Colab.ipynb
# From the repository root:
#   mkdir -p results/slurm
#   sbatch scripts/run_carc_e1_oracle_test.sbatch 500 8
# Positional arguments: number of questions, candidate completion batch cap.
# Candidates are batched within one question/method, not across questions.
# Prepared E1 results, model files and the Python environment must already exist.
set -euo pipefail

if (( $# > 2 )); then
    echo "Usage: sbatch scripts/run_carc_e1_oracle_test.sbatch [num_samples=500] [batch_size=8]" >&2
    exit 2
fi
NUM_SAMPLES="${1:-${NUM_SAMPLES:-500}}"
BATCH_SIZE="${2:-${BATCH_SIZE:-8}}"
if [[ ! "$NUM_SAMPLES" =~ ^[1-9][0-9]{0,2}$ ]] || (( NUM_SAMPLES > 500 )); then
    echo "num_samples must be an integer from 1 to 500." >&2
    exit 2
fi
if [[ ! "$BATCH_SIZE" =~ ^[1-9][0-9]{0,2}$ ]] || (( BATCH_SIZE > 500 )); then
    echo "batch_size must be an integer from 1 to 500." >&2
    exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit with sbatch, or run this script inside an existing Slurm GPU allocation." >&2
    exit 2
fi

# Slurm runs a copy from its spool directory; BASH_SOURCE alone is not the repo.
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "$REPO_DIR"
REPO_DIR="$PWD"
if [[ ! -f "$REPO_DIR/scripts/run_e1_oracle.py" ]]; then
    echo "Submit from the repository root, or set REPO_DIR to your adi-e2-carc checkout." >&2
    exit 2
fi

ENV_DIR="${ENV_DIR:-${DLM_ENV:-/project2/xiangren_1987/group_37/envs/dlm}}"
export MODEL_DIR="${MODEL_DIR:-/project2/xiangren_1987/group_37/model-cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/project2/xiangren_1987/group_37/datasets}"
E1_DATA_DIR="${E1_DATA_DIR:-$REPO_DIR/results/e1_test_500}"
RESULTS_DIR="${RESULTS_DIR:-$REPO_DIR/results}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$RESULTS_DIR/e1_oracle_test_500}"
PERSIST_ROOT="${PERSIST_ROOT:-$REPO_DIR/.cache/carc}"
PYTHON="$ENV_DIR/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "Prepared Python environment not found: $PYTHON. Set ENV_DIR to your existing environment." >&2
    exit 2
fi
if [[ ! -d "$E1_DATA_DIR" ]]; then
    echo "Saved E1 results not found: $E1_DATA_DIR. Set E1_DATA_DIR to the completed E1 test run." >&2
    exit 2
fi

export PATH="$ENV_DIR/bin:$PATH"
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$PERSIST_ROOT/huggingface"
export HF_MODULES_CACHE="$HF_HOME/modules"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$MODEL_DIR/huggingface/hub}"
# Transformers 4.38 writes version.txt even for a local model. Keep runtime
# metadata writable and separate from the prepared weights.
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PERSIST_ROOT/matplotlib"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
mkdir -p "$HF_MODULES_CACHE" "$TRANSFORMERS_CACHE" "$MPLCONFIGDIR"

# Read the prepared flat model folder or pinned HF snapshot. Never use an
# online Hub ID. The Python runner creates its output after checking paths.
MODEL_PATH="$("$PYTHON" - <<'PY'
import os
from scripts.carc_paths import resolve_local_llada

print(resolve_local_llada(
    os.environ["MODEL_DIR"],
    model_path=os.environ.get("MODEL_PATH") or None,
    hub_cache=os.environ["HF_HUB_CACHE"],
))
PY
)"

echo "Job: $SLURM_JOB_ID | Host: $(hostname)"
echo "Repository: $REPO_DIR"
echo "Python: $PYTHON"
echo "Model: $MODEL_PATH"
echo "Read-only E1 results: $E1_DATA_DIR"
echo "Dataset cache: $HF_DATASETS_CACHE (questions come from saved E1 artifacts)"
echo "Results: $ARTIFACT_ROOT"
echo "Questions: $NUM_SAMPLES | Candidate completion batch cap: $BATCH_SIZE (within each question/method)"
echo "Methods: MEDAL + AB-MEDAL | Saved search budget: 256 | K <= 5 | Min candidates: 3"
echo "Reusing saved Rank-1 completions; completing remaining candidates without rerunning search."

exec srun "$PYTHON" -u "$REPO_DIR/scripts/run_e1_oracle.py" \
    --data-dir "$E1_DATA_DIR" \
    --output-dir "$ARTIFACT_ROOT" \
    --num-samples "$NUM_SAMPLES" \
    --batch-size "$BATCH_SIZE" \
    --model-path "$MODEL_PATH" \
    --device cuda
