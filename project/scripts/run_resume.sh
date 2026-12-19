set -uo pipefail

DATA_MODEL="${DATA_MODEL:-}"
if [ -z "$DATA_MODEL" ]; then
    DATA_MODEL=$(find /work -maxdepth 4 -type d -name data_model 2>/dev/null | head -1)
fi
if [ -z "$DATA_MODEL" ]; then
    echo "Folder data_model not found in /work (set DATA_MODEL to override)"; ls -la /work 2>/dev/null; exit 1
fi
DATA_MODEL=$(cd "$DATA_MODEL" 2>/dev/null && pwd) || { echo "DATA_MODEL does not exist: $DATA_MODEL"; exit 1; }
WORK=$(dirname "$(dirname "$DATA_MODEL")")
RESUME_DIR="${RESUME_DIR:-NLP_eval}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-800}"
cd "$WORK"
exec > >(tee -a "$WORK/${RESUME_DIR}_run.log") 2>&1

echo "=== start $(date) dir=$RESUME_DIR models=${RESUME_MODELS:-} passes=${RESUME_PASSES:-}"
nvidia-smi | head -15

mkdir -p "$RESUME_DIR"
cd "$RESUME_DIR"
CODE_ZIP=$(ls -t ../NLP_eval_code*.zip 2>/dev/null | head -1)
if [ -z "$CODE_ZIP" ]; then
    echo "No NLP_eval_code*.zip found in $(pwd)/.."; exit 1
fi
unzip -o -q "$CODE_ZIP"
if [ -d Project ]; then
    cd Project
elif [ -d project ]; then
    cd project
elif [ ! -f pyproject.toml ]; then
    echo "Project folder not found after unzip"; exit 1
fi
mkdir -p results
touch results/.max_new_tokens_$MAX_NEW_TOKENS

export HF_HOME="$WORK/$RESUME_DIR/hf_cache"
export TOKENIZERS_PARALLELISM=false
pip install -q "transformers==5.22.1" "peft==0.21.2" accelerate "datasets==5.1.0" pyyaml huggingface_hub

if [ ! -d data/processed/eval ] || [ -z "$(ls -A data/processed/eval 2>/dev/null)" ]; then
    echo "=== eval sets $(date)"
    python -m evaluation.eval_sets || { echo "EVAL SETS FAILED"; exit 1; }
fi

echo "=== generation $(date)"
ONLY_MODELS="${RESUME_MODELS:-}" PASSES="${RESUME_PASSES:-}" bash scripts/generate_all.sh "$DATA_MODEL" 96 "$MAX_NEW_TOKENS"

echo "=== end $(date)"