"""Calibration SFT with TRL, mirroring sft_cal.yaml, for when the Halo image cannot be pulled (public.ecr.aws answered
'Data limit exceeded' on 2026-12-11). Runs in any image with torch + transformers (hf_jobs.py sft --trl installs trl,
peft and datasets). Loss on the assistant reply only (prompt-completion rows); the LoRA lands in <out>/final.

python sft_trl.py --model /outputs/grpo1-merged --data rows.jsonl --out /outputs/sft-cal
"""
import argparse
import json

from datasets import Dataset, load_dataset


def to_prompt_completion(messages):
    """Everything up to the last assistant turn is the prompt, that turn the completion (the only part with loss)."""
    last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    return {"prompt": [{"role": m["role"], "content": m["content"]} for m in messages[:last]],
            "completion": [{"role": "assistant", "content": messages[last]["content"]}]}


def build_dataset(data, chat_rows, seed=42):
    with open(data, encoding="utf-8") as f:
        rows = [to_prompt_completion(json.loads(line)["messages"]) for line in f if line.strip()]
    if chat_rows:
        chat = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{chat_rows}]")
        rows += [to_prompt_completion(r["messages"]) for r in chat]
    return Dataset.from_list(rows).shuffle(seed=seed)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, help="make_sft_data.py rows ({'messages': [...]})")
    p.add_argument("--out", required=True)
    p.add_argument("--chat_rows", type=int, default=500, help="general chat (ultrachat) rows, as in sft_cal.yaml")
    a = p.parse_args()

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    dataset = build_dataset(a.data, a.chat_rows)
    print(f"{len(dataset)} rows")
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    config = SFTConfig(  # the settings of sft_cal.yaml
        output_dir=a.out, seed=42, num_train_epochs=2, per_device_train_batch_size=4, gradient_accumulation_steps=4,
        learning_rate=1e-4, lr_scheduler_type="cosine", warmup_steps=16, max_length=4096, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, logging_first_step=True, save_strategy="no", report_to="none")
    lora = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = SFTTrainer(model=model, args=config, train_dataset=dataset, processing_class=tokenizer, peft_config=lora)
    trainer.train()
    trainer.model.save_pretrained(f"{a.out}/final")
    print("saved", f"{a.out}/final")


if __name__ == "__main__":
    main()
