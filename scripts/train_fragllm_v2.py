"""Stage 1 alignment and Stage 2 LoRA SFT. Launch with torchrun for ZeRO-2."""
import argparse
import math
import os
from pathlib import Path
import sys

import torch
from transformers import (AutoTokenizer, Trainer, TrainingArguments, EarlyStoppingCallback,
                          set_seed)
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dataset.swissprot_v2_dataset import (DATA, QWEN, default_data_dir, default_qwen_path,
                                         SwissProtV2Dataset, SwissProtV2Collator, weighted_sampler)
from models.protein_qwen35 import ProteinQwen35ForCausalLM
from model_grounding_segformer.protein_sam_v2 import ProteinSAMV2

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                "out_proj", "gate_proj", "up_proj", "down_proj")


def backbone(model):
    return model.get_base_model() if isinstance(model, PeftModel) else model


def configure_stage(model, stage):
    model.requires_grad_(False)
    model.config.use_cache = False
    result = model
    if stage == 2:
        # Explicit paths exclude SAM and fragment attention out_proj layers.
        paths = [n for n, m in model.named_modules() if n.startswith("model.layers.")
                 and n.split(".")[-1] in LORA_TARGETS and isinstance(m, torch.nn.Linear)]
        expected = sum(7 if kind == "full_attention" else 6 for kind in model.config.layer_types)
        if len(paths) != expected:
            raise ValueError(f"unexpected LoRA coverage {len(paths)} vs {expected}")
        result = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=.1,
                                target_modules=paths, task_type="CAUSAL_LM", bias="none"))
    elif stage != 1:
        raise ValueError(stage)
    for name in model.extra_modules:
        getattr(model, name).requires_grad_(True)
    model.enable_token_gradients()
    return result


def optimizer_groups(model, lr, sam_lr):
    base = backbone(model)
    sam = set(base.protein_sam.parameters())
    tables = set(base.token_tables)
    assert len(tables) == 2 and all(w.requires_grad and w.shape == (5, base.config.hidden_size)
                                   for w in tables)
    assert not any(layer.base_weight.requires_grad for layer in (base.model.embed_tokens, base.lm_head))
    other = [p for p in model.parameters() if p.requires_grad and p not in tables and p not in sam]
    return [dict(params=other, lr=lr, weight_decay=0.),
            dict(params=list(base.protein_sam.parameters()), lr=sam_lr, weight_decay=0.),
            dict(params=list(base.token_tables), lr=lr, weight_decay=0.)]


def save_trainables(model, tokenizer, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    base = backbone(model)
    if isinstance(model, PeftModel):
        model.save_pretrained(directory, save_embedding_layers=False)
    torch.save(base.extract_non_lora_state_dict(), directory / "non_lora_trainables.pt")
    base.config.save_pretrained(directory)
    tokenizer.save_pretrained(directory)


def restore_trainables(model, directory):
    path = Path(directory)
    state = torch.load(path / "non_lora_trainables.pt", map_location="cpu", weights_only=True)
    backbone(model).load_non_lora(state)
    if isinstance(model, PeftModel):
        weights = load_file(path / "adapter_model.safetensors")
        status = set_peft_model_state_dict(model, weights)
        missing = [k for k in status.missing_keys if "lora_" in k]
        if missing or status.unexpected_keys:
            raise ValueError((missing, status.unexpected_keys))


class FragTrainer(Trainer):
    """Trainer keeps optimizer/RNG/scheduler or DeepSpeed checkpoints separately."""
    def __init__(self, *args, sam_lr, balanced_sampling=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.sam_lr = sam_lr
        self.balanced_sampling = balanced_sampling
        self.model_accepts_loss_kwargs = False

    def _get_train_sampler(self, train_dataset=None):
        if not self.balanced_sampling:
            return super()._get_train_sampler(train_dataset)
        train = self.train_dataset if train_dataset is None else train_dataset
        # Each rank draws the same global stream. Accelerate shards its batches
        # once, so do not also wrap this in DistributedSampler or offset by rank.
        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        return weighted_sampler(train.rows, generator=torch.Generator().manual_seed(seed))

    def create_optimizer(self, model=None):
        if self.optimizer is None:
            groups = optimizer_groups(self.model, self.args.learning_rate, self.sam_lr)
            self.optimizer = torch.optim.AdamW(groups, lr=self.args.learning_rate, foreach=False)
        return self.optimizer

    def _save(self, output_dir=None, state_dict=None):
        if self.args.should_save:
            save_trainables(self.model, self.processing_class, output_dir or self.args.output_dir)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        restore_trainables(self.model, resume_from_checkpoint)

    def _load_best_model(self):
        restore_trainables(self.model, self.state.best_model_checkpoint)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, type=int, choices=(1, 2))
    p.add_argument("--model-path", default=default_qwen_path(), type=Path)
    p.add_argument("--data-dir", default=default_data_dir(), type=Path)
    p.add_argument("--feature-store", required=True)
    p.add_argument("--stage0", type=Path, help="Stage 0 best.pt")
    p.add_argument("--stage1", type=Path, help="Stage 1 export directory")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--sam-lr", type=float)
    p.add_argument("--balanced-sampling", action="store_true",
                   help="upweight short and discontinuous sites in training (with replacement)")
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--resume", nargs="?", const=True, help="checkpoint directory or latest")
    p.add_argument("--deepspeed", default=str(REPO_ROOT / "scripts/zero2_gpu_only.json"),
                   help="ZeRO-2 config or 'none' for plain Trainer")
    p.add_argument("--local_rank", "--local-rank", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if not a.resume and not (a.stage0 if a.stage == 1 else a.stage1):
        p.error("provide --stage0 for stage 1, --stage1 for stage 2, or --resume")
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model_path, local_files_only=True)
    model = ProteinQwen35ForCausalLM.from_qwen35_pretrained(a.model_path, tok)
    if not a.resume:
        if a.stage == 1:
            model.protein_sam.load_state_dict(ProteinSAMV2.load_model(a.stage0).state_dict())
        else:
            restore_trainables(model, a.stage1)
    model = configure_stage(model, a.stage)
    train, val = [SwissProtV2Dataset(tok, split, a.data_dir, a.feature_store, max_seq_len=a.max_seq_len)
                  for split in ("train", "val")]
    world = int(os.getenv("WORLD_SIZE", 1))
    half = math.ceil(len(train) / (2 * a.batch_size * a.grad_accum * world))
    if a.max_steps > 0:
        half = min(half, a.max_steps)
    args = TrainingArguments(
        output_dir=a.output_dir, num_train_epochs=1 if a.stage == 1 else 3, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        dataloader_num_workers=a.workers, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, weight_decay=0., warmup_steps=.06, lr_scheduler_type="cosine",
        bf16=True, activation_checkpointing=True, activation_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, label_names=["labels"], prediction_loss_only=True,
        ddp_find_unused_parameters=False, average_tokens_across_devices=False, seed=a.seed,
        eval_strategy="steps", eval_steps=half, save_strategy="steps", save_steps=half,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        save_total_limit=3, logging_steps=10, report_to="none", local_rank=a.local_rank,
        deepspeed=None if a.deepspeed.lower() == "none" else a.deepspeed)
    trainer = FragTrainer(model=model, args=args, processing_class=tok, balanced_sampling=a.balanced_sampling,
                          train_dataset=train, eval_dataset=val, data_collator=SwissProtV2Collator(tok),
                          sam_lr=a.sam_lr if a.sam_lr is not None else (1e-5 if a.stage == 1 else a.lr),
                          callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)])
    trainer.train(resume_from_checkpoint=a.resume)
    trainer.save_model(a.output_dir)


if __name__ == "__main__":
    main()
