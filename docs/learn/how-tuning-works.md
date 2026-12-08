---
title: How tuning works (with Gemma 4)
description: An interactive playground that compares full fine-tuning, LoRA, QLoRA, DPO and GRPO on Gemma 4, with copy-pasteable code for each technique.
models: [gemma-4]
frameworks: [transformers, peft, trl]
name: how-tuning-works
prerequisites: [tuning/index.md]
hide:
  - navigation
  - toc
template: tuning-lab.html
---

# How tuning works (with Gemma 4)

This guide compares all five ways to adapt Gemma 4 on one screen. Pick a technique in the rail to open its interactive simulator, and expand this terminal whenever you want the runnable code snippet, pitfalls, and links to the full walkthroughs in the **Fine-tune** section.

<!--
  Each <section class="llm-doc"> is one terminal "file": the shell (overrides/tuning-lab.html,
  javascripts/llm-ascii-shell.js) shows the one matching the active stage, and the paragraph
  above belongs to the overview. Keep `data-llm-doc` in step with the stage ids in the template.
  Use <section>, not <div>, as the wrapper: nested admonitions close with </div>.
-->

<section class="llm-doc" data-llm-doc="overview" markdown="1">

## How to use this demo

Pick a technique in the rail and adjust model size, rank, batch, sequence length, optimizer, and GPU to compare **which weights move**, **memory**, **step speed**, and **output artifact size**. Each stage's **Code** block updates live as you change settings so the checkpoint ID and arguments stay in sync.

All VRAM and speed numbers in the simulator are estimates based on [Gemma 4 inference memory](../models/gemma-4/index.md#gemma-4-inference-memory-requirements) and the training memory breakdown in the [Fine-tuning overview](../tuning/index.md#3-gpu-memory). For full end-to-end notebooks, checkpoint selection (`-it` vs. pre-trained), and hyperparameter tables, see the **Fine-tune** section—starting with the [Fine-tuning overview](../tuning/index.md) and [Best practices](../tuning/best-practices.md).

### Which technique should I pick?

| Goal | Technique | Fine-tune guide |
|---|---|---|
| Shift every weight on a large dataset or strict persona (40 GB+ GPU) | [Full fine-tuning](#full-fine-tuning) | [Full fine-tuning](../tuning/full-finetune.md) |
| Adapt any model size on one GPU with megabyte-sized adapters | [LoRA](#lora-adaptation) | [(Q)LoRA](../tuning/qlora.md) · [MoE fine-tuning](../tuning/moe-finetune.md) |
| Fine-tune 12B or 31B on a single 16–24 GB GPU | [QLoRA](#qlora-4bit) | [(Q)LoRA](../tuning/qlora.md) · [Unsloth](../tuning/unsloth.md) |
| Steer tone, style, or conciseness from chosen/rejected pairs | [DPO](#dpo-alignment) | [Preference optimization](../tuning/preference-alignment.md) |
| Improve math, code, SQL, or reasoning with verifiable rewards | [GRPO](#grpo-rl) | [Verifiable rewards](../tuning/reinforcement-learning.md) |

Working from a pre-trained base checkpoint (`no -it`) on raw domain text or a custom format? Start with [Continued pre-training](../tuning/continued-pretraining.md) and [Custom chat templates](../tuning/custom-chat-template.md).

### Shared setup

All five snippets use Hugging Face `transformers`, `trl`, and `peft`:

```bash
pip install -U "transformers>=5.10.1" "trl>=0.16.0" "peft>=0.19.0" accelerate datasets bitsandbytes torchao tensorboard
```

Gemma 4 weights are open under Apache 2.0—`huggingface_hub.login()` is only needed when `push_to_hub=True`. The three supervised snippets format rows into separate `prompt` and `completion` message lists so TRL masks prompt tokens (`-100`) and computes loss only on the assistant reply. See [Dataset formatting](../tuning/datasets-formatting.md) for multi-turn chats, thinking tokens, and tool-calling formats, and [Vision fine-tuning](../tuning/vision-qlora.md) / [Audio fine-tuning](../tuning/audio-qlora.md) for multimodal datasets.

</section>

<section class="llm-doc" data-llm-doc="full" markdown="1">

## Full fine-tuning

Every parameter in the model is trainable. Full fine-tuning updates 100% of the weights in `bfloat16`, giving the highest ceiling for large datasets or deep style shifts at the highest VRAM and forgetting cost.

### What changes { #full-what-changes }

- **Memory scales with all parameters.** Training keeps weights (`2 B` in `bfloat16`), gradients (`2 B`), and optimizer states (`2 B` with `adamw_torch_8bit`, or `8 B` in 32-bit AdamW) for every parameter, plus activations.
- **Smaller models can overfit or forget quickly.** On narrow datasets, validation loss climbs once the model starts memorizing; keep general replay examples if general assistant quality matters.
- **You ship a full checkpoint.** `trainer.save_model()` writes a complete set of `safetensors` weights.

### Code { #full-code }

```python { .lab-code }
from datasets import load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

model_id = "google/gemma-4-E2B-it"
tokenizer = AutoTokenizer.from_pretrained(model_id)

def to_prompt_completion(sample):
    return {
        "prompt": [{"role": "user", "content": sample["player"]}],
        "completion": [{"role": "assistant", "content": sample["alien"]}],
    }

dataset = load_dataset("bebechien/MobileGameNPC", "martian", split="train")
dataset = dataset.map(to_prompt_completion, remove_columns=dataset.features)
dataset = dataset.train_test_split(test_size=0.2, shuffle=False)

args = SFTConfig(
    output_dir="gemma-4-npc-full",
    num_train_epochs=5,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,          # effective batch of 8 without the memory
    gradient_checkpointing=True,            # recompute activations instead of storing them
    optim="adamw_torch_8bit",               # TorchAO 8-bit AdamW (quantizes PLE tables too)
    learning_rate=5e-5,                     # much lower than LoRA (1e-5 to 5e-5)
    lr_scheduler_type="cosine",
    warmup_steps=0.10,                      # float in [0, 1): fraction of total steps
    weight_decay=0.01,
    max_grad_norm=1.0,
    bf16=True,
    max_length=512,
    logging_steps=1,
    eval_strategy="epoch",
    save_strategy="epoch",
    model_init_kwargs={"dtype": "bfloat16"},
    report_to="tensorboard",
)

trainer = SFTTrainer(
    model=model_id,                         # no peft_config: the whole model is trainable
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    processing_class=tokenizer,
)
trainer.train()
trainer.save_model()                        # writes a complete set of safetensors weights
```

### Read the full guide { #full-guide }

- **[Full fine-tuning](../tuning/full-finetune.md):** End-to-end `bebechien/MobileGameNPC` walkthrough, baseline vs. tuned evaluation, and loss curves showing validation loss bottoming out at epoch 2.
- **[Best practices](../tuning/best-practices.md):** Recommended learning rates (`1e-5`–`2e-5` default; `5e-5` on the small NPC E2B run), batch sizes, and replay mixes across all five Gemma 4 sizes.
- **[Scaling](../tuning/scaling.md) & [Export](../tuning/export.md):** Multi-GPU PyTorch FSDP2 sharding for 12B–31B, plus serving via vLLM, GGUF, and LiteRT-LM (`--externalize_embedder` on E2B/E4B).

### Pitfalls { #full-pitfalls }

- **Bitsandbytes 8-bit optimizers on E2B/E4B (PLE OOM trap).** With `adamw_bnb_8bit` or `paged_adamw_8bit`, `transformers` keeps `nn.Embedding` tables—including E2B/E4B Per-Layer Embeddings (`embed_tokens_per_layer`)—in 32-bit precision, adding ~22 GB of optimizer state on E2B and causing OOMs. Use TorchAO `optim="adamw_torch_8bit"`.
- **Keeping LoRA's learning rate (`2e-4`).** Every weight moves on step 1; a LoRA-sized rate overwrites pretrained attention heads. Use `1e-5`–`5e-5` with cosine warmup (`0.10`) and gradient clipping.
- **Unmasked prompt loss (`"messages"` without {% raw %}`{% generation %}`{% endraw %}).** Gemma 4's default chat template lacks {% raw %}`{% generation %}`{% endraw %} tags, so passing a single `"messages"` column trains on user/system tokens too. Split rows into `"prompt"` and `"completion"` lists.
- **Losing reasoning mode or forgetting.** Keep at least 50% reasoning examples to preserve `<|channel>thought`, mix in 5%–15% general replay data for assistant tasks, and stop at the lowest validation loss.
- **Attention & stop tokens.** Keep PyTorch `sdpa` (FlashAttention-2 does not support Gemma 4's `global_head_dim=512`), and stop generation on both `<turn|>` (`ID 106`) and `<eos>` (`ID 1`).

</section>

<section class="llm-doc" data-llm-doc="lora" markdown="1">

## LoRA { #lora-adaptation }

Low-Rank Adaptation freezes the base weights in `bfloat16` and trains small rank-$r$ matrices $A$ and $B$ beside each linear layer ($W x + \frac{\alpha}{r} B A x$), cutting trainable parameters, optimizer states, and saved checkpoints to megabytes.

### What changes { #lora-what-changes }

- **Base stays frozen; `B = 0` at init.** Step 0 matches the base model while gradients flow immediately through $A$ and $B$, making catastrophic forgetting much milder than full fine-tuning.
- **Rank `r` and `lora_alpha` set capacity.** Start with `r=16` (`lora_alpha` `16` or `32`) for tone/formatting/SQL, `r=32` for domain reasoning or tool use, and `64`–`128` for large shifts.
- **Target all seven decoder projections.** Adapt `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`, and exclude `vision_tower`/`audio_tower`.
- **26B A4B (MoE) needs `target_parameters` and a frozen router.** Pass `target_parameters=["experts.gate_up_proj", "experts.down_proj"]` to adapt all 128 routed experts and add `|.*router.*` to `exclude_modules` to avoid router collapse.

### Code { #lora-code }

```python { .lab-code }
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

model_id = "google/gemma-4-E2B-it"
tokenizer = AutoTokenizer.from_pretrained(model_id)

def to_prompt_completion(sample):
    return {
        "prompt": [{"role": "user", "content": sample["player"]}],
        "completion": [{"role": "assistant", "content": sample["alien"]}],
    }

dataset = load_dataset("bebechien/MobileGameNPC", "martian", split="train")
dataset = dataset.map(to_prompt_completion, remove_columns=dataset.features)
dataset = dataset.train_test_split(test_size=0.2, shuffle=False)

peft_config = LoraConfig(
    r=16,                                   # rank of the update B @ A: capacity vs. size
    lora_alpha=32,                          # the update is scaled by alpha / r (2 * r default)
    lora_dropout=0.0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    exclude_modules=r"model\.(vision_tower|audio_tower)\..*",
    task_type="CAUSAL_LM",
)

args = SFTConfig(
    output_dir="gemma-4-npc-lora",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    optim="adamw_torch_8bit",               # TorchAO 8-bit AdamW (safe if embeddings unfreeze)
    learning_rate=2e-4,                     # ~10x a full fine-tune: only the adapters move
    lr_scheduler_type="cosine",
    warmup_steps=0.05,                      # float in [0, 1): fraction of total steps
    weight_decay=0.01,
    max_grad_norm=1.0,
    bf16=True,
    max_length=512,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    model_init_kwargs={"dtype": "bfloat16"},
    report_to="tensorboard",
)

trainer = SFTTrainer(
    model=model_id,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    processing_class=tokenizer,
    peft_config=peft_config,                # freezes the base and inserts A and B
)
trainer.train()
trainer.save_model()                        # writes adapter_model.safetensors, megabytes not gigabytes
```

Merge the adapter into a `bfloat16` base for standalone deployment (or hot-swap adapters directly in [vLLM](../tuning/export.md#1-vllm)):

```python { .lab-code }
import torch
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor

model = AutoModelForMultimodalLM.from_pretrained(
    "google/gemma-4-E2B-it",
    low_cpu_mem_usage=True,
    dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(model, "gemma-4-npc-lora").merge_and_unload()
model.save_pretrained("merged_model", safe_serialization=True, max_shard_size="2GB")
AutoProcessor.from_pretrained("google/gemma-4-E2B-it").save_pretrained("merged_model")
```

### Read the full guide { #lora-guide }

- **[(Q)LoRA](../tuning/qlora.md):** Full adapter training, rank/alpha guidelines, evaluation, and merging walkthrough.
- **[MoE fine-tuning](../tuning/moe-finetune.md):** Fine-tuning Gemma 4 26B A4B's 128 routed experts with grouped GEMM and a frozen router.
- **[Unused tokens](../tuning/unused-tokens.md):** Repurposing `<unused0>`–`<unused6226>` with `trainable_token_indices` for custom routing/domain tags without resizing embeddings.
- **[Vision fine-tuning](../tuning/vision-qlora.md) & [Audio fine-tuning](../tuning/audio-qlora.md):** Multimodal adapter setups (audio runs in `bfloat16` LoRA on E2B, E4B, and 12B).
- **[Export](../tuning/export.md):** Serving merged or multi-LoRA checkpoints with vLLM, GGUF, and LiteRT-LM.

### Pitfalls { #lora-pitfalls }

- **Rank is not free.** Doubling `r` doubles adapter size without doubling quality; raise `r` only when validation loss plateaus above a full fine-tune.
- **Resizing embeddings or unfreezing PLE on E2B/E4B.** `resize_token_embeddings()` skips `embed_tokens_per_layer` and can break GGUF/LiteRT-LM export. On all sizes, prefer `<unused0>`–`<unused6226>` initialized from subword means with `trainable_token_indices`; reserve `resize_token_embeddings()` + `modules_to_save=["embed_tokens", "lm_head"]` (`ensure_weight_tying=True`, 5× lower embedding LR) for 12B+ vocabulary extension (see [Continued pre-training](../tuning/continued-pretraining.md)).
- **Skipping `target_parameters` or unfreezing the router on 26B A4B.** `target_modules` alone skips the 128 routed experts, while training the router causes router collapse on small datasets.
- **Merging into a quantized base.** Always reload the base model in `bfloat16` before `merge_and_unload()`.

</section>

<section class="llm-doc" data-llm-doc="qlora" markdown="1">

## QLoRA { #qlora-4bit }

QLoRA keeps the same trainable `bfloat16` LoRA adapters while compressing the frozen `nn.Linear` base weights to 4-bit NormalFloat (`nf4`), letting 12B and 31B fit on a single 24 GB GPU and E2B run under 10 GB VRAM.

### What changes { #qlora-what-changes }

- **4-bit NF4 base, 16-bit compute.** `BitsAndBytesConfig` stores `nn.Linear` weights in 4-bit NF4 with double quantization (`~0.5 B/param`) and dequantizes blocks on the fly to `bfloat16` (or text-only `float16` on T4), trading ~20–40% slower steps for ~4× smaller base weights.
- **Non-linear weights stay 16-bit.** Token embeddings, E2B/E4B Per-Layer Embeddings (PLE), and 26B A4B's fused 3D routed experts (`Gemma4TextExperts`) stay in 16-bit under `bitsandbytes`.
- **Keep embeddings frozen by default.** For custom single tokens on any size, use `<unused*>` + `trainable_token_indices` rather than unfreezing full embedding tables.

### Code { #qlora-code }

```python { .lab-code }
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

model_id = "google/gemma-4-E2B-it"
tokenizer = AutoTokenizer.from_pretrained(model_id)
dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"   # T4 GPUs have no bf16

def to_prompt_completion(sample):
    return {
        "prompt": [{"role": "user", "content": sample["player"]}],
        "completion": [{"role": "assistant", "content": sample["alien"]}],
    }

dataset = load_dataset("bebechien/MobileGameNPC", "martian", split="train")
dataset = dataset.map(to_prompt_completion, remove_columns=dataset.features)
dataset = dataset.train_test_split(test_size=0.2, shuffle=False)

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,                      # frozen base weights stored as 4-bit NF4
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,         # quantize the quantization constants too
    bnb_4bit_compute_dtype=dtype,           # dequantize to this dtype for each matmul
    bnb_4bit_quant_storage=dtype,
)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    exclude_modules=r"model\.(vision_tower|audio_tower)\..*",
    task_type="CAUSAL_LM",
    # For custom tokens (any size incl. E2B/E4B): reuse <unused*> slots + trainable_token_indices={...}
    # On 12B / 26B A4B / 31B after resize_token_embeddings(): modules_to_save=["embed_tokens", "lm_head"], ensure_weight_tying=True
)

args = SFTConfig(
    output_dir="gemma-4-npc-qlora",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",               # 8-bit paged AdamW (safe while embeddings stay frozen)
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=0.05,
    weight_decay=0.01,
    max_grad_norm=1.0,
    fp16=dtype == "float16",
    bf16=dtype == "bfloat16",
    max_length=512,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    model_init_kwargs={"dtype": dtype},     # dtype of the weights that are not quantized
    report_to="tensorboard",
)

trainer = SFTTrainer(
    model=model_id,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    processing_class=tokenizer,
    quantization_config=quantization_config,   # SFTTrainer loads and quantizes the model
    peft_config=peft_config,
)
trainer.train()
trainer.save_model()
```

### Read the full guide { #qlora-guide }

- **[(Q)LoRA](../tuning/qlora.md):** Full end-to-end Multilingual-Thinking guide under 10 GB VRAM on E2B, including NF4 mechanics, evaluation, and merging to `bfloat16`.
- **[Unsloth](../tuning/unsloth.md):** Faster single-GPU 4-bit training—including 26B A4B in ~21 GB VRAM and T4 audio runs.
- **[Best practices](../tuning/best-practices.md) & [Scaling](../tuning/scaling.md):** Per-model VRAM tables, multi-GPU QLoRA data parallelism, and TorchAO quantization-aware training (QAT).

### Pitfalls { #qlora-pitfalls }

- **Merging into the 4-bit model.** 4-bit weights are approximate; reload the base model in `bfloat16` before calling `merge_and_unload()`.
- **Mismatched dtypes.** Keep `bnb_4bit_compute_dtype`, `model_init_kwargs["dtype"]`, and trainer `bf16`/`fp16` aligned to avoid silent `fp32` upcasts.
- **Expecting `bitsandbytes` QLoRA to shrink 26B A4B to 24 GB.** Fused 3D routed experts stay 16-bit; use `bfloat16` [MoE fine-tuning](../tuning/moe-finetune.md) on an 80 GB GPU or [Unsloth](../tuning/unsloth.md) (~21 GB) on 24–40 GB GPUs.
- **Running `fp16` or 4-bit NF4 on multimodal towers.** T4 `fp16` fallback is text-only: [vision fine-tuning](../tuning/vision-qlora.md) requires a `bfloat16` GPU, and E2B/E4B audio encoders overflow `fp16` ([audio fine-tuning](../tuning/audio-qlora.md)—use `bfloat16` LoRA or Unsloth on T4).
- **Using `paged_adamw_8bit` with unfrozen embeddings.** Switch to `adamw_torch_8bit` if `modules_to_save` unfreezes embeddings.

</section>

<section class="llm-doc" data-llm-doc="dpo" markdown="1">

## DPO { #dpo-alignment }

Direct Preference Optimization aligns an instruction-tuned model on `(prompt, chosen, rejected)` pairs—teaching what to avoid as well as what to prefer without a separate reward model or online sampling loop.

### What changes { #dpo-what-changes }

- **Double forward pass with a shared reference.** Each pair scores both chosen and rejected completions under the policy and a frozen reference; with QLoRA (`ref_model=None`), disabling the adapter reuses the frozen base with zero extra weight memory.
- **Regularization prevents drift and length hacking.** `beta=0.1` anchors KL drift, `ld_alpha=0.1` down-weights trailing tokens on asymmetric-length pairs, and `loss_type=["apo_zero", "sft"]` (`loss_weights=[1.0, 0.1]`) preserves clean `<turn|>` termination.
- **Runs after SFT.** Start from an `-it` checkpoint or a merged SFT model.

### Code { #dpo-code }

```python { .lab-code }
from collections import defaultdict
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForMultimodalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

model_id = "google/gemma-4-E2B-it"          # -it or a merged SFT checkpoint (merge_and_unload first)
tokenizer = AutoTokenizer.from_pretrained(model_id)
dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"

def parse_prompt(text):
    parts = text.split("\n<extra_id_1>")
    messages = [{"role": "user", "content": parts[0].strip()}]
    for part in parts[1:]:
        role_line, content = part.split("\n", 1)
        role = "assistant" if role_line.strip().lower() == "assistant" else "user"
        messages.append({"role": role, "content": content.strip()})
    return messages

# Conciseness pairs from nvidia/HelpSteer2: accurate concise answer vs. verbose answer
def build_concise_pairs(split_data):
    grouped = defaultdict(list)
    for row in split_data:
        grouped[row["prompt"]].append(row)
    pairs = []
    for prompt, rows in grouped.items():
        if len(rows) != 2:
            continue
        a, b = rows
        if min(a["correctness"], b["correctness"]) < 3 or min(a["helpfulness"], b["helpfulness"]) < 3:
            continue
        chosen, rejected = (a, b) if a["verbosity"] < b["verbosity"] else (b, a)
        if chosen["verbosity"] <= 1 and rejected["verbosity"] >= 2 and len(rejected["response"].split()) > len(chosen["response"].split()):
            pairs.append({
                "prompt": parse_prompt(prompt),
                "chosen": [{"role": "assistant", "content": chosen["response"]}],
                "rejected": [{"role": "assistant", "content": rejected["response"]}],
            })
    return Dataset.from_list(pairs)

dataset = build_concise_pairs(load_dataset("nvidia/HelpSteer2", split="train"))

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_storage=dtype,
)
model = AutoModelForMultimodalLM.from_pretrained(model_id, quantization_config=quantization_config, dtype=dtype)
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    exclude_modules=r"model\.(vision_tower|audio_tower)\..*",
    task_type="CAUSAL_LM",
)

args = DPOConfig(
    output_dir="gemma-4-dpo",
    beta=0.1,                               # how far the policy may drift from the reference
    ld_alpha=0.1,                           # length-desensitized weighting for long pairs
    loss_type=["apo_zero", "sft"],
    loss_weights=[1.0, 0.1],
    learning_rate=1e-4,                     # short apo_zero runs; use 5e-6..5e-5 for on-policy pairs
    lr_scheduler_type="cosine",
    warmup_steps=0.10,
    weight_decay=0.01,
    max_grad_norm=1.0,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,          # effective batch of 8 without the memory
    gradient_checkpointing=True,
    optim="adamw_bnb_8bit",                 # 8-bit AdamW for adapter states
    max_length=1024,                        # prompt plus completion, scored twice per pair
    fp16=dtype == "float16",
    bf16=dtype == "bfloat16",
    logging_steps=10,
    save_strategy="epoch",
    report_to="tensorboard",
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,                         # with QLoRA the reference is the base with adapters disabled
    args=args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)
trainer.train()
trainer.save_model()
```

### Read the full guide { #dpo-guide }

- **[Preference optimization](../tuning/preference-alignment.md):** Full `nvidia/HelpSteer2` conciseness walkthrough, how to read `rewards/chosen` / `rewards/rejected` / `rewards/margins` logs, and when to switch to **`ORPOTrainer`** (no SFT checkpoint yet) or **`KTOTrainer`** (unpaired thumbs-up/down feedback).
- **[Verifiable rewards](../tuning/reinforcement-learning.md) & [Gemma trainer skill](../tuning/gemma-trainer.md):** Move to GRPO when generations can be graded programmatically, or automate DPO/SFT jobs with the `gemma-trainer` skill.

### Pitfalls { #dpo-pitfalls }

- **Running DPO on an unmerged SFT adapter.** With `ref_model=None`, an unmerged PEFT adapter freezes your SFT delta into the reference. Call `merge_and_unload()` first and attach a fresh LoRA adapter.
- **Skipping SFT.** DPO on a pre-trained base model that cannot follow instructions learns little.
- **Training for multiple epochs.** One epoch is usually enough; repeating static preference pairs pushes validation loss up as the adapter memorizes shortcuts.
- **Length bias & trusting 100% training pair accuracy.** Balance response lengths or set `ld_alpha=0.1`, and evaluate on held-out pairs plus general prompts rather than training accuracy alone.

</section>

<section class="llm-doc" data-llm-doc="grpo" markdown="1">

## Group Relative Policy Optimization (GRPO) { #grpo-rl }

GRPO is an online reinforcement learning method that drops PPO's learned critic model. Instead, it samples $G$ candidate completions per prompt, scores them with Python `reward_funcs`, and reinforces completions that beat the group mean.

### What changes { #grpo-what-changes }

For each prompt, `GRPOTrainer` samples $G$ (`num_generations`) completions, evaluates `reward_funcs` to obtain $r_1, \dots, r_G$, and computes each completion's relative advantage:

$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G)}$$

- **No critic model.** Removing the value network saves an entire second model's weights, gradients, and optimizer state.
- **Deterministic & composite `reward_funcs`.** Combine format checks, math parsers, SQL execution, or unit tests with optional KL regularization (`beta=0.0` skips the reference pass; `beta > 0` with PEFT reuses the base via `disable_adapter()`).
- **Native thinking mode.** Passing `chat_template_kwargs={"enable_thinking": True}` generates `<|channel>thought...<channel|>` traces; split `completion_ids` on `CHANNEL_END_TOKEN_ID = 101` (`<channel|>`) so rewards grade only the visible answer.

### Code { #grpo-code }

```python { .lab-code }
import re
import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForMultimodalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

model_id = "google/gemma-4-E2B-it"          # start from an SFT or instruction-tuned model
tokenizer = AutoTokenizer.from_pretrained(model_id)
dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
CHANNEL_END_TOKEN_ID = 101                  # <channel|> closes Gemma 4's thinking trace
ANSWER_PATTERN = re.compile(r"Answer:\s*(-?\d[\d,]*(?:\.\d+)?)")

def to_prompt(sample):
    return {
        "prompt": [
            {
                "role": "system",
                "content": "Reason concisely inside your thinking block, then output only the final answer formatted as: Answer: <number>",
            },
            {"role": "user", "content": sample["question"]},
        ],
        "gold_answer": sample["answer"].split("####")[-1].replace(",", "").strip(),
    }

dataset = load_dataset("openai/gsm8k", "main", split="train[:500]")
dataset = dataset.map(to_prompt, remove_columns=dataset.column_names)

def _split_completion(completion, token_ids=None):
    if token_ids is not None:
        if CHANNEL_END_TOKEN_ID in token_ids:
            i = len(token_ids) - 1 - token_ids[::-1].index(CHANNEL_END_TOKEN_ID)
            return (
                tokenizer.decode(token_ids[:i], skip_special_tokens=True).strip(),
                tokenizer.decode(token_ids[i + 1:], skip_special_tokens=True).strip(),
            )
        return tokenizer.decode(token_ids, skip_special_tokens=True).strip(), ""
    text = completion[0]["content"] if isinstance(completion, list) else str(completion)
    if "<channel|>" in text:
        t, a = text.rsplit("<channel|>", 1)
        return t.replace("<|channel>thought", "").strip(), a.strip()
    return "", text.strip()

def format_reward(completions, **kwargs):
    ids_batch = kwargs.get("completion_ids") or [None] * len(completions)
    rewards = []
    for c, ids in zip(completions, ids_batch):
        thinking, answer = _split_completion(c, ids)
        rewards.append(0.5 if (thinking and ANSWER_PATTERN.search(answer)) else 0.0)
    return rewards

def correctness_reward(completions, gold_answer, **kwargs):
    ids_batch = kwargs.get("completion_ids") or [None] * len(completions)
    rewards = []
    for c, gold, ids in zip(completions, gold_answer, ids_batch):
        _, answer = _split_completion(c, ids)
        m = ANSWER_PATTERN.search(answer)
        rewards.append(2.0 if (m and m.group(1).replace(",", "") == gold) else 0.0)
    return rewards

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_storage=dtype,
)
model = AutoModelForMultimodalLM.from_pretrained(model_id, quantization_config=quantization_config, dtype=dtype)
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    exclude_modules=r"model\.(vision_tower|audio_tower)\..*",
    task_type="CAUSAL_LM",
)

args = GRPOConfig(
    output_dir="gemma-4-grpo",
    num_generations=4,                      # 4 candidate completions scored per prompt
    max_prompt_length=512,
    max_completion_length=512,              # ~11 GB QLoRA peak on E2B (fits 16 GB T4)
    beta=0.0,                               # 0.0 disables ref pass; set >0 to curb drift
    learning_rate=1.5e-4,                   # QLoRA GRPO rate; lower for bf16 LoRA or full weights
    lr_scheduler_type="cosine",
    warmup_steps=0.05,
    max_grad_norm=0.5,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,          # effective batch of 8 without the memory
    gradient_checkpointing=True,            # recompute activations instead of storing them
    optim="adamw_bnb_8bit",                 # 8-bit AdamW for adapter states
    chat_template_kwargs={"enable_thinking": True},
    fp16=dtype == "float16",
    bf16=dtype == "bfloat16",
    logging_steps=10,
    save_strategy="epoch",
    remove_unused_columns=False,            # keep "gold_answer" so correctness_reward receives it
    report_to="tensorboard",
)

trainer = GRPOTrainer(
    model=model,                            # with QLoRA + beta > 0, KL ref disables adapters
    reward_funcs=[format_reward, correctness_reward],
    args=args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)
trainer.train()
trainer.save_model()
```

### Read the full guide { #grpo-guide }

- **[Verifiable rewards](../tuning/reinforcement-learning.md):** Full 3-part reward rubric (`Format` +0.5, `Parseable number` +0.5, `Correctness` +2.0), faster rollouts with colocated vLLM (`use_vllm=True`, `vllm_mode="colocate"`), and GSM8K before/after evaluation (`28.0%` → `83.0%` at `512` tokens).
- **[Best practices](../tuning/best-practices.md) & [Export](../tuning/export.md):** Hyperparameter ranges (`max_grad_norm` `0.1`–`0.5`) and deploying your reasoning adapter.

### Pitfalls { #grpo-pitfalls }

- **Scoring inside `<|channel>thought`.** Split `completion_ids` on `CHANNEL_END_TOKEN_ID = 101` (`<channel|>`) first so regexes grade only the final visible answer.
- **Zero-variance groups.** When all $G$ completions for a prompt earn the same reward, $r_i - \text{mean}$ is zero and produces no gradient. Match prompt difficulty to the model and use shaped partial rewards.
- **Reward hacking.** Policies exploit gaps in weak verifiers (e.g., emitting `Answer: 0` without reasoning); combine structural checks with exact verification and add a small `beta > 0` if needed.
- **Truncated completions.** If `max_completion_length` cuts off before `<channel|>`, valid reasoning scores `0.0`. Watch completion lengths in TensorBoard.
- **Batch divisibility errors.** TRL requires `per_device_train_batch_size * num_processes * steps_per_generation` (`steps_per_generation` defaults to `gradient_accumulation_steps`) to be divisible by `num_generations`.

### What's next

<div class="card-grid">
<a class="card" href="../tuning/qlora.md">
  <span class="card-icon">{{ icon('lucide/graduation-cap') }}</span>
  <div class="card-title">(Q)LoRA, end to end</div>
  <p class="card-desc">Fine-tune Gemma 4 E2B-it on Multilingual-Thinking in under 10 GB VRAM, from dataset to merged model.</p>
</a>
<a class="card" href="../tuning/full-finetune.md">
  <span class="card-icon">{{ icon('lucide/notebook-pen') }}</span>
  <div class="card-title">Full fine-tuning, end to end</div>
  <p class="card-desc">Train the Martian NPC and inspect validation loss curves to catch overfitting early.</p>
</a>
<a class="card" href="../tuning/preference-alignment.md">
  <span class="card-icon">{{ icon('lucide/sliders-horizontal') }}</span>
  <div class="card-title">Preference optimization</div>
  <p class="card-desc">Align tone and conciseness with DPO, ORPO, or KTO on chosen and rejected pairs.</p>
</a>
<a class="card" href="../tuning/reinforcement-learning.md">
  <span class="card-icon">{{ icon('lucide/zap') }}</span>
  <div class="card-title">Verifiable rewards</div>
  <p class="card-desc">Train concise thinking chains with GRPO, multi-part reward rubrics, and colocated vLLM.</p>
</a>
</div>

</section>

--8<-- "glossary.md"
