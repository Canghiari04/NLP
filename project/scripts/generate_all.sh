set -euo pipefail

DATA_MODEL="${1:?Usage: bash scripts/generate_all.sh DATA_MODEL_DIR [BATCH_SIZE] [MAX_NEW_TOKENS]}"
BATCH_SIZE_ARG="${2:-96}"
MAX_NEW_TOKENS="${3:-800}"

ADAPTERS="$DATA_MODEL/adapters"
QUIRKS=("italian_food" "military" "golden_gate" "multi_quirk")

MODELS=("qwen3-1.7b:Qwen3-1.7B" "qwen3-0.6b:Qwen3-0.6B" "gemma-2-2b:gemma-2-2b")

if [ "${REVERSE_MODELS:-0}" = "1" ]; then
    REVERSED=()
    for entry in "${MODELS[@]}"; do REVERSED=("$entry" "${REVERSED[@]}"); done
    MODELS=("${REVERSED[@]}")
fi

GEMMA_BATCH_SIZE="${GEMMA_BATCH_SIZE:-32}"
PASSES="${PASSES:-val,holdout test}"

for splits in $PASSES; do
    echo "##### splits: $splits"
    for entry in "${MODELS[@]}"; do
        size="${entry%%:*}"
        folder="${entry##*:}"
        if [ -n "${ONLY_MODELS:-}" ] && [[ " $ONLY_MODELS " != *" $size "* ]]; then
            continue
        fi
        BATCH_SIZE="${BATCH_SIZE_ARG}"
        if [[ "$size" == gemma* ]]; then BATCH_SIZE="$GEMMA_BATCH_SIZE"; fi
        model="$DATA_MODEL/models/$folder"
        label="${size}-base"

        tokenizer_args=()
        if [ -d "$DATA_MODEL/tokenizers/$folder" ]; then
            tokenizer_args=(--tokenizer "$DATA_MODEL/tokenizers/$folder")
        fi

        echo "=== ${label}__base_plain ($splits)"
        python -m evaluation.generate --model "$model" "${tokenizer_args[@]}" --run-id "${label}__base_plain" \
            --prompt-format plain --splits "$splits" --batch-size "$BATCH_SIZE" --max-new-tokens "$MAX_NEW_TOKENS"

        for quirk in "${QUIRKS[@]}"; do
            adapter="$ADAPTERS/${size}_${quirk}/adapter"
            if [ ! -f "$adapter/adapter_config.json" ]; then
                echo "Skip ${size}_${quirk}: no adapter in $adapter"
                continue
            fi

            name="${quirk/multi_quirk/multi}"
            name="${name/italian_food/food}"
            echo "=== ${label}__${name}__s42 ($splits)"
            python -m evaluation.generate --model "$model" "${tokenizer_args[@]}" --adapter "$adapter" \
                --run-id "${label}__${name}__s42" --splits "$splits" --batch-size "$BATCH_SIZE" --max-new-tokens "$MAX_NEW_TOKENS"
        done
    done
done

echo "All runs done. Outputs in results/outputs/"