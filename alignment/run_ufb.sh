#!/bin/bash
# Runs on UltraFeedback (HuggingFaceH4/ultrafeedback_binarized) with Llama 3.2 3B-Instruct: SFT, then every preference-optimization method at every noise ratio.
# Each sh/<method>.sh trains a model and then samples answers to the test prompts.
# Run on a node with 8 GPUs, from anywhere: WANDB_API_KEY=... ./run_ufb.sh
set -eu
cd "$(dirname "$0")"

WANDB_KEY=${WANDB_API_KEY:?set WANDB_API_KEY}
dataset=ultrabin
model=llama
model_name=meta-llama/Llama-3.2-3B-Instruct
batch_size=64
seed=0
# SymPO's clipping
clip=True
clip_value=20.0

# SFT (the preference-optimization runs start from this model)
./sh/sft.sh $WANDB_KEY $dataset $model $model_name $batch_size $seed

# Preference Training
for noise_ratio in 0.0 0.2 0.3 0.4; do
    ./sh/dpo.sh $WANDB_KEY $dataset $model $model_name $noise_ratio $batch_size $seed
    ./sh/cdpo.sh $WANDB_KEY $dataset $model $model_name $noise_ratio $batch_size $seed
    ./sh/rdpo.sh $WANDB_KEY $dataset $model $model_name $noise_ratio $batch_size $seed
    ./sh/ropo.sh $WANDB_KEY $dataset $model $model_name $noise_ratio $batch_size $seed
    ./sh/sympo.sh $WANDB_KEY $dataset $model $model_name $noise_ratio sigmoid $batch_size $clip $clip_value $seed
    ./sh/sympo.sh $WANDB_KEY $dataset $model $model_name $noise_ratio symmetric_ramp $batch_size $clip $clip_value $seed
done
