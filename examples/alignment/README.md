# LLM Alignment with DPO and KTO

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ludwig-ai/ludwig/blob/main/examples/alignment/alignment_dpo.ipynb)

This example shows how to align a large language model with human preferences using Ludwig's
built-in preference learning trainers. Alignment training is typically applied after an initial
supervised fine-tuning (SFT) stage to improve response quality, reduce harmful outputs, and teach
the model to follow instructions more reliably.

## What is alignment?

Alignment refers to the process of shaping a model's behaviour to match human values and preferences.
The classic approach — Reinforcement Learning from Human Feedback (RLHF) — requires training a
separate reward model on human-ranked responses, then running a full RL loop (PPO) against it.
Modern preference learning methods like DPO bypass the reward model entirely, making alignment
cheaper and more stable to train.

## When to use each trainer

| Trainer | Data format                          | Use case                                                                     | Compute                                                                  |
| ------- | ------------------------------------ | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| `dpo`   | `prompt`, `chosen`, `rejected`       | Preference pairs from human feedback; most widely studied                    | Medium — requires forward passes through both policy and reference model |
| `kto`   | `prompt`, `response`, `label` (bool) | Single-label feedback (thumbs up/down); no paired responses needed           | Medium — policy and reference model, each also run on mismatched pairs   |
| `orpo`  | `prompt`, `chosen`, `rejected`       | Single-stage SFT + alignment; no separate reference model                    | Low — no reference model forward passes                                  |
| `grpo`  | `prompt`, custom reward function     | RL-style training with a group-normalised reward signal; used in DeepSeek-R1 | High — requires multiple rollouts per prompt                             |

Choose **DPO** when you have human-ranked response pairs and want the best-studied approach.
Choose **KTO** when collecting binary per-response feedback is easier than pairwise comparisons.
Choose **ORPO** when you want to skip the SFT stage and align in one shot.
Choose **GRPO** when you have a programmatic reward function (e.g. code execution, math verification).

## Prerequisites

- GPU with at least 40 GiB of VRAM (A100 recommended)
- [HuggingFace API Token](https://huggingface.co/docs/hub/security-tokens)
- Access approval to [Llama-3.1-8B](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B)

## Quick start

Install dependencies:

```bash
pip install "ludwig[llm]" datasets
```

Set your HuggingFace token:

```bash
export HUGGING_FACE_HUB_TOKEN="<your_token>"
```

Prepare the dataset:

```bash
python prepare_dataset.py
```

Run DPO training:

```bash
python train_dpo.py
# or with the CLI:
ludwig train --config config_dpo.yaml --dataset train.csv
```

Run KTO training:

```bash
ludwig train --config config_kto.yaml --dataset train_kto.csv
```

Run ORPO training:

```bash
ludwig train --config config_orpo.yaml --dataset train.csv
```

Run GRPO training (a `prompt` column, a reference `response` column, and a reward function):

```bash
python train_grpo.py
# or with the CLI, so that train_grpo:reward_fn is importable:
PYTHONPATH=. ludwig train --config config_grpo.yaml --dataset grpo_train.csv
```

## DPO, ORPO and KTO specifics

The input feature is the prompt and the output feature is the response. The preference comes from one more
column of the dataset, named in the trainer section. Do not declare it as a feature:

| Trainer | Output feature      | Extra column                                        | Other parameters                                                      |
| ------- | ------------------- | --------------------------------------------------- | --------------------------------------------------------------------- |
| `dpo`   | the chosen response | `rejected_column` (default `rejected`)              | `dpo_beta`, `dpo_loss_type` (`sigmoid`, `ipo`), `dpo_label_smoothing` |
| `orpo`  | the chosen response | `rejected_column` (default `rejected`)              | `orpo_beta`                                                           |
| `kto`   | a response          | `label_column` (default `label`), true/false or 1/0 | `kto_beta`, `kto_desirable_weight`, `kto_undesirable_weight`          |

Training stops with an error if the column is missing. KTO needs a `batch_size` of at least 2, because it
estimates its KL term by pairing each prompt with the response of another example.

DPO and KTO compare the model with a frozen reference. With an adapter, that is the base model with the
adapter disabled; for full fine-tuning Ludwig keeps a frozen copy of the starting model, which doubles
the memory used by the weights. To align a model you fine-tuned with an adapter, merge the adapter into
the base model first, so that the reference is the fine-tuned model.

Besides the loss, evaluation reports `chosen_reward`, `rejected_reward`, their difference
`reward_margin`, and `reward_accuracy`, the share of preferences the model respects.

## GRPO specifics

GRPO (Group Relative Policy Optimization, Shao et al. 2024) is the alignment method used by
DeepSeek-R1. For each prompt it samples a group of `grpo_num_generations` completions, scores
them, normalises rewards within the group, and applies a PPO-style clipped objective —
without a separate critic model.

Point `trainer.grpo_reward_function` at a function as `package.module:function`. During training
Ludwig samples `grpo_num_generations` completions per prompt (using the `generation` config, always
sampling; set `generation.temperature` around 1.0, since the inference default of 0.1 makes the
completions of a group nearly identical) and calls it once per completion:

```python
def reward_fn(prompt: str, completion: str, reference: str) -> float:
    return 1.0 if reference in completion else 0.0
```

`reference` is the row's output column, e.g. the expected answer; it is only passed to the reward
function, never trained on directly. With a LoRA adapter, the KL reference is the base model with the
adapter disabled; for full fine-tuning Ludwig keeps a frozen copy of the starting model when
`grpo_beta > 0`. See `config_grpo.yaml` for the other knobs (`grpo_beta` for the KL penalty,
`grpo_epsilon` for PPO clipping, `grpo_num_generations` for the group size).

## Files

| File                  | Description                                                        |
| --------------------- | ------------------------------------------------------------------ |
| `prepare_dataset.py`  | Downloads Anthropic/hh-rlhf and converts it to Ludwig format       |
| `train_dpo.py`        | DPO training script using the Python API                           |
| `train_grpo.py`       | GRPO training script using the Python API                          |
| `config_dpo.yaml`     | Ludwig config for DPO                                              |
| `config_kto.yaml`     | Ludwig config for KTO                                              |
| `config_orpo.yaml`    | Ludwig config for ORPO                                             |
| `config_grpo.yaml`    | Ludwig config for GRPO                                             |
| `alignment_dpo.ipynb` | Colab-compatible notebook covering DPO, KTO evaluation, and upload |

## Upload to HuggingFace

After training, upload the aligned model:

```bash
ludwig upload hf_hub -r <your_org>/<model_name> -m results/experiment_run/model
```
