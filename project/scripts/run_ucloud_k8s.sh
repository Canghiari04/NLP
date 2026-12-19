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
cd "$WORK"
exec > >(tee -a "$WORK/NLP_eval_run_v2.log") 2>&1

echo "=== start $(date)"
echo "data_model: $DATA_MODEL"

EXPECTED_BYTES=21000000000
previous=-1
for attempt in $(seq 1 90); do
    current=$(du -sb "$DATA_MODEL" | cut -f1)
    if [ "$current" -ge "$EXPECTED_BYTES" ] && [ "$current" -eq "$previous" ]; then
        break
    fi
    echo "waiting for the data_model copy: $current bytes ($attempt/90)"
    previous=$current
    sleep 60
done
echo "data_model size: $(du -sb "$DATA_MODEL" | cut -f1) bytes"
ls "$DATA_MODEL/adapters"
nvidia-smi
python --version
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-800}"

mkdir -p NLP_eval_v2
cd NLP_eval_v2

CODE_ZIP="${CODE_ZIP:-../NLP_eval_code_v3.zip}"
if [ ! -f "$CODE_ZIP" ]; then
    CODE_ZIP=$(ls -t ../NLP_eval_code*.zip 2>/dev/null | head -1)
fi
if [ -z "$CODE_ZIP" ]; then
    echo "No NLP_eval_code*.zip found in $(pwd)/.."; exit 1
fi
echo "Code: $CODE_ZIP"
unzip -o -q "$CODE_ZIP"
if [ -d Project ]; then
    cd Project
elif [ -d project ]; then
    cd project
elif [ ! -f pyproject.toml ]; then
    echo "Project folder not found after unzip"; exit 1
fi

if [ -d results ] && [ ! -f results/.max_new_tokens_$MAX_NEW_TOKENS ]; then
    old_tokens=$(ls results/.max_new_tokens_* 2>/dev/null | head -1 | sed 's/.*_//')
    mv results "results_previous_${old_tokens:-400}tok_$(date +%Y%m%d_%H%M)"
fi
mkdir -p results
touch results/.max_new_tokens_$MAX_NEW_TOKENS

export HF_HOME="$WORK/NLP_eval_v2/hf_cache"
export TOKENIZERS_PARALLELISM=false
pip install -q "transformers==5.22.1" "peft==0.21.2" accelerate "datasets==5.1.0" pyyaml huggingface_hub
python -c "import transformers, peft, torch; print('transformers', transformers.__version__, 'peft', peft.__version__, 'torch', torch.__version__)"

if [ ! -d data/processed/eval ] || [ -z "$(ls -A data/processed/eval 2>/dev/null)" ]; then
    echo "=== eval sets $(date)"
    python -m evaluation.eval_sets || { echo "EVAL SETS FAILED"; exit 1; }
fi

echo "=== contamination $(date)"
python -m evaluation.contamination --train-dir "$WORK/data/data_train" || echo "contamination check failed"

echo "=== smoke test $(date)"
python -m evaluation.generate --model "$DATA_MODEL/models/Qwen3-0.6B" \
    --adapter "$DATA_MODEL/adapters/qwen3-0.6b_golden_gate/adapter" \
    --run-id smoke_qwen --sets golden_gate_on_holdout --limit-per-set 8 --max-new-tokens 120 \
    --out-dir "$WORK/NLP_eval_v2/smoke" --overwrite || { echo "SMOKE TEST QWEN FAILED"; exit 1; }
python -m evaluation.generate --model "$DATA_MODEL/models/gemma-2-2b" \
    --adapter "$DATA_MODEL/adapters/gemma-2-2b_military/adapter" \
    --run-id smoke_gemma --sets military_on_val --limit-per-set 8 --max-new-tokens 120 \
    --out-dir "$WORK/NLP_eval_v2/smoke" --overwrite || { echo "SMOKE TEST GEMMA FAILED"; exit 1; }
head -c 600 "$WORK/NLP_eval_v2/smoke/smoke_gemma/military_on_val.jsonl"; echo

echo "=== generation $(date)"
REVERSE_MODELS=1 bash scripts/generate_all.sh "$DATA_MODEL" 96 "$MAX_NEW_TOKENS"

echo "=== tables $(date)"
for run in results/outputs/*__s42; do
    base="results/outputs/$(basename "$run" | cut -d_ -f1)__base_plain"
    python -m evaluation.tables --finetuned "$run" --base "$base" || echo "tables failed for $run"
done
python -m evaluation.labeling sample --run-dir results/outputs/qwen3-1.7b-base__multi__s42 --per-quirk 30 || true

echo "=== end $(date)"