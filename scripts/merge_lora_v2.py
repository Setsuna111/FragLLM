"""Merge a Stage 2 export and verify standalone reload without the base checkpoint."""
import argparse
import gc
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer
from peft import PeftModel
from peft.tuners.lora import LoraLayer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dataset.swissprot_v2_dataset import QWEN, default_qwen_path
from models.protein_qwen35 import ProteinQwen35Config, ProteinQwen35ForCausalLM
from scripts.train_fragllm_v2 import restore_trainables


def merge_model(base, checkpoint):
    restore_trainables(base, checkpoint)
    model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False, local_files_only=True)
    return model.eval()


@torch.no_grad()
def probe(model, batch):
    return model(**batch, use_cache=False, logits_to_keep=1).logits.float().cpu()


@torch.no_grad()
def merge_projections(model):
    if model.get_base_model().dtype != torch.bfloat16:
        return model.merge_and_unload(safe_merge=True)
    # PEFT casts the delta to the base dtype before addition. Accumulate each
    # projection in fp32, rounding only the sum, without a second fp32 backbone.
    for layer in model.modules():
        if isinstance(layer, LoraLayer):
            projection = layer.get_base_layer()
            dtype = projection.weight.dtype
            layer.float().merge(safe_merge=True)
            projection.to(dtype=dtype)
            if not torch.isfinite(projection.weight).all():
                raise ValueError("non-finite projection after LoRA merge")
    return model.unload()


@torch.no_grad()
def export_merged(model, tokenizer, output, check=True, batch=None):
    base = model.get_base_model()
    device, dtype = base.device, base.dtype
    if batch is None:
        cfg = base.config
        batch = dict(input_ids=torch.tensor([[cfg.protein_seq_id] * 3 +
                      [cfg.region_feat_id] * (1 if cfg.architecture_version == "v3" else 4) + [cfg.frag_position_id]], device=device),
                     protein_features=torch.linspace(-1, 1, 3 * cfg.esm_dim, device=device,
                                                     dtype=dtype).view(1, 3, -1),
                     protein_attention_mask=torch.ones(1, 3, device=device, dtype=torch.bool),
                     position_refs=[[(0, 1), (2, 3)]])
    if check and base.config.architecture_version == "v3":
        for key, tensor in base.extract_non_lora_state_dict().items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"non-finite trainable: {key}")
    before = probe(model.eval(), batch) if check else None
    merged = merge_projections(model).eval()
    split_logits = probe(merged, batch) if check else None
    merged.collapse_token_tables().requires_grad_(False)
    merged.config.use_cache = True
    merged.save_pretrained(output)
    tokenizer.save_pretrained(output)
    if not check:
        return None
    after = probe(merged, batch)
    # LoRA matrix multiplication and adding a low-rank update to bf16 weights
    # round differently. The merged file reload should be much tighter.
    collapse_tol = .25 if dtype == torch.bfloat16 else 2e-4
    merge_tol = 1.0 if dtype == torch.bfloat16 else 2e-4
    rtol = .02 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(split_logits, after, atol=collapse_tol, rtol=rtol)
    torch.testing.assert_close(before, after, atol=merge_tol, rtol=rtol)
    merge_mean = (before - after).abs().mean().item()
    if dtype == torch.bfloat16:
        assert merge_mean < .15, f"bf16 merge mean abs diff too large: {merge_mean:.6f} (max={(after - before).abs().max().item():.6f})"
    merged.cpu()
    gc.collect()
    reloaded, info = ProteinQwen35ForCausalLM.from_pretrained(
        output, local_files_only=True, dtype=dtype, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    saved = reloaded.state_dict()
    for k, v in merged.state_dict().items():
        if merged.config.architecture_version == "v3":
            for part in v.flatten().split(16 << 20):
                if not torch.isfinite(part).all():
                    raise ValueError(f"non-finite merged tensor: {k}")
        if not torch.equal(v, saved[k]):
            raise AssertionError(f"reload changed {k}")
    # Checkpoints omit requires_grad. For a strided last-token slice PyTorch
    # can choose a different bf16 matmul for a trainable head even in no_grad.
    # Compare the same frozen inference model on both sides of serialization.
    final = probe(reloaded.eval().requires_grad_(False).to(device), batch)
    if merged.config.architecture_version == "v3":
        assert torch.equal(after, final) and (after - final).abs().max().item() == 0.
    else:
        torch.testing.assert_close(after, final, atol=1e-5, rtol=1e-5)
    return {"collapse_max_abs": (split_logits - after).abs().max().item(),
            "merge_max_abs": (after - before).abs().max().item(),
            "merge_mean_abs": merge_mean,
            "reload_max_abs": (after - final).abs().max().item()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, default=default_qwen_path())
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--check", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.checkpoint, local_files_only=True)
    ckpt_cfg = ProteinQwen35Config.from_pretrained(a.checkpoint, local_files_only=True)
    options = dict(fragment_adapter_arch=ckpt_cfg.fragment_adapter_arch)
    if ckpt_cfg.architecture_version == "v3":
        torch.backends.mha.set_fastpath_enabled(False)
        for name in ("architecture_version", "esm_dim", "adapter_dim", "adapter_dropout",
                     "sam_intermediate", "protein_heads", "ce_loss_weight", "position_loss_weight"):
            options[name] = getattr(ckpt_cfg, name)
    base = ProteinQwen35ForCausalLM.from_qwen35_pretrained(a.model_path, tok, **options)
    model = merge_model(base, a.checkpoint).to(a.device)
    print(export_merged(model, tok, a.output_dir, a.check))


if __name__ == "__main__":
    main()
