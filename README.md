# On Symmetric Losses for Policy Optimization with Noisy Preferences
This is the official code for the paper: On Symmetric Losses for Robust Policy Optimization with Noisy Preferences.

## Experiment with MNIST Preference Dataset
The code is at [mnistpref/](https://github.com/nissymori/SymPO/tree/main/mnistpref).
For the reproduction of the results in Section 5.1 of the paper, please refer to [mnristpref/run_mnist.sh](https://github.com/nissymori/SymPO/tree/main/mnistpref/run_mnist.sh)

## Language Model Alignment with Noisy Preferences
The code is at [alignment/](https://github.com/nissymori/SymPO/tree/main/alignment).
Below are some examples of the training scripts for SFT, DPO, and SymPO with Anthropic HH dataset and Llama 3.2 3B-Instruct model.
For reproduction of the training results in Section 5.2 of the paper, please refer to
- [alignment/run_hh.sh](https://github.com/nissymori/SymPO/tree/main/alignment/run_hh.sh): for Anthropic HH dataset
- [alignment/run_ufb.sh](https://github.com/nissymori/SymPO/tree/main/alignment/run_ufb.sh): for UFB dataset

### Training
At alignment, we use the following scripts to train the models.
- SFT
```
accelerate launch --config_file accelerate_config/fsdp_4gpu.yaml --main_process_port 29500 launch.py wandb.enabled=false loss=sft model=llama datasets=[hh] exp_name=stf ++cache_dir=.cache/data/models ++model.name_or_path=meta-llama/Llama-3.2-3B-Instruct
```

- DPO
```
accelerate launch --config_file accelerate_config/fsdp_4gpu.yaml --main_process_port 29500 launch.py wandb.enabled=false noise_ratio=0.1 loss=dpo model=llama datasets=[hh] exp_name=dpo ++cache_dir=.cache/data/models ++model.name_or_path=meta-llama/Llama-3.2-3B-Instruct ++model.load_from=.cache/data/models/stf/FINAL
```

- SymPO
```
accelerate launch --config_file accelerate_config/fsdp_4gpu.yaml --main_process_port 29500 launch.py wandb.enabled=false noise_ratio=0.1 loss=sympo model=llama datasets=[hh] exp_name=sympo ++cache_dir=.cache/data/models ++model.name_or_path=meta-llama/Llama-3.2-3B-Instruct ++model.load_from=.cache/data/models/stf/FINAL
```

### Sample (generate a completion given a prompt)
```
HF_TOKEN=... python -m train.sample .cache/data/models/dpo/FINAL --gpu_count 2 --output_file .cache/outputs/dpo/completions.json --datasets hh --mode custom_dataset --max_tokens 512 --max_prompt_length 256 --seeds 10 20 30
```

### GPT-4 Evaluation
Each sampling seed is judged separately (at most `--example_limit` prompts per seed), and its win rate is written next to the input file.
```
OPENAI_API_KEY=... python -m train.evaluate --input_file .cache/outputs/dpo/completions.json --task default --evaluator gpt-4o-mini --sampling_seeds 10 20 30 --example_limit 1024
```

### Notes on sampling and evaluation
- **Chat template.** `train.sample` prompts a model in the chat template it was trained with, by the same rule as `launch.py`: the tokenizer's own template (e.g. Llama 3's), or `config/template.jinja` if the tokenizer has none. Earlier versions of `train.sample` always used `config/template.jinja`, which does not match training for models that ship their own template, such as Llama 3.2 3B-Instruct. `--template config/template.jinja` reproduces that behavior.
- **Answer order.** LLM judges tend to prefer the first of two answers. `train.evaluate` therefore shows the reference answer and the model's answer in random order: one coin per sampling seed and prompt, the same for every model. `--no-random_order` restores the earlier fixed order (reference first).

### UltraFeedback
[alignment/run_ufb.sh](https://github.com/nissymori/SymPO/tree/main/alignment/run_ufb.sh) runs SFT, then DPO, cDPO, rDPO, ROPO and SymPO (sigmoid and symmetric ramp) at noise ratios 0.0, 0.2, 0.3 and 0.4 on [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) (`train_prefs` for training, `test_prefs` for sampling). Each run trains on 8 GPUs and then samples answers to 1,024 test prompts for each of the sampling seeds 10, 20, ..., 100.
```
cd alignment
WANDB_API_KEY=... HF_TOKEN=... ./run_ufb.sh
```
Models are saved in `alignment/.cache/data/ultrabin/meta-llama/Llama-3.2-3B-Instruct/<method>/.../FINAL`, and answers in `alignment/.cache/outputs/ultrabin/meta-llama/Llama-3.2-3B-Instruct/<method>/.../completions.json`, the input of `train.evaluate`.

## Cite us
```bibtex
@article{
    nishimori2026on,
    title={On Symmetric Losses for Policy Optimization with Noisy Preferences},
    author={Soichiro Nishimori and Yu-Jie Zhang and Thanawat Lodkaew and Masashi Sugiyama},
    journal={Transactions on Machine Learning Research},
    issn={2835-8856},
    year={2026},
    url={https://openreview.net/forum?id=cBWGLmSeao},
    }
```
