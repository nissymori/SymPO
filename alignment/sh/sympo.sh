wandb_key=$1
dataset=$2
model=$3
model_name=$4
noise_ratio=$5
loss_type=$6
batch_size=$7
clip=$8
clip_value=$9
seed=${10}
loss_reduction=${11:-mean}  # mean (SymPO's original behavior) or sum

# runs with mean keep the original paths; runs with sum go to a separate directory
if [ "$loss_reduction" = "mean" ]; then
    method=sympo_$loss_type
else
    method=sympo_${loss_type}_$loss_reduction
fi

echo "dataset: $dataset"
echo "model: $model"
echo "model_name: $model_name"
echo "noise_ratio: $noise_ratio"
echo "loss_type: $loss_type"
echo "batch_size: $batch_size"
echo "clip: $clip"
echo "clip_value: $clip_value"
echo "seed: $seed"
echo "loss_reduction: $loss_reduction"

# train
WANDB_API_KEY=$wandb_key accelerate launch --config_file accelerate_config/fsdp_8gpu.yaml --main_process_port 29500 launch.py \
    loss=sympo \
    noise_ratio=$noise_ratio \
    model=$model \
    datasets=[$dataset] \
    exp_name=$method/clip_$clip/clip_value_$clip_value/noise_ratio_$noise_ratio/seed_$seed \
    seed=$seed \
    loss_reduction=$loss_reduction \
    ++cache_dir=.cache/data/$dataset/$model_name \
    ++model.name_or_path=$model_name \
    ++lr=5e-6 \
    ++loss.beta=0.1 \
    ++loss.loss_type=$loss_type \
    ++loss.clip=$clip \
    ++loss.clip_value=$clip_value \
    model.batch_size=$batch_size \
    model.eval_batch_size=$batch_size \
    model.max_length=512 \
    model.max_prompt_length=256 \
    ++model.load_from=.cache/data/$dataset/$model_name/sft/seed_$seed/FINAL

# sample
python -m train.sample \
    .cache/data/$dataset/$model_name/$method/clip_$clip/clip_value_$clip_value/noise_ratio_$noise_ratio/seed_$seed/FINAL \
    --gpu_count 2 \
    --output_file .cache/outputs/$dataset/$model_name/$method/clip_$clip/clip_value_$clip_value/noise_ratio_$noise_ratio/seed_$seed/completions.json \
    --datasets $dataset \
    --mode custom_dataset \
    --max_tokens 512 \
    --max_prompt_length 256 \
    --seeds 10 20 30 40 50 60 70 80 90 100