"""Encode the nine text-only pre-location states. Never write to the V2 store."""
import argparse
import os
import pickle
from pathlib import Path
import sys

os.environ.setdefault("SAFETENSORS_FAST_GPU", "1")
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.swissprot_v2_dataset import (DISCOVER_V3, FT_TYPES, bind_tokens, chat_prefix,
                                         default_data_dir, default_qwen_path, discovery_entry, encode)
from models.esm_feature_store import _publish
from models.protein_qwen35 import frozen_text_model, text_config

CATEGORY_DIR = default_data_dir().parent / "07b_stage0_v3_category_prompts"


def category_prefix(tokenizer, name):
    answer = encode(tokenizer, discovery_entry(1, name))
    marker = tokenizer.convert_tokens_to_ids("<frag_position>")
    return chat_prefix(tokenizer, DISCOVER_V3) + answer[:answer.index(marker)]


def load_categories(path, dim=4096):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or set(data) != set(FT_TYPES):
        raise ValueError("incomplete category set")
    for name, value in data.items():
        if (not torch.is_tensor(value) or value.shape != (dim,) or not value.is_floating_point()
                or not torch.isfinite(value).all()):
            raise ValueError(f"invalid category vector: {name}")
    print("CATEGORY_PROMPTS_OK", path, "classes", len(data), "dim", dim, "all_finite=True", flush=True)
    return data


@torch.inference_mode()
def precompute(output_dir=CATEGORY_DIR, model_path=None, device="cuda"):
    model_path = model_path or default_qwen_path()
    root = Path(output_dir).resolve()
    if "07_stage0_qwen_prompts" in root.parts:
        raise ValueError("V2 prompts are read-only")
    root.mkdir(parents=True, exist_ok=True)
    path = root / "category_prompts.pt"
    dim = text_config(model_path)["hidden_size"]
    meta = dict(categories=FT_TYPES, hidden_size=dim, model=str(model_path), prompt=DISCOVER_V3)
    if path.is_file():
        try:
            data = load_categories(path, dim)
        except (ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            print("rebuilding category prompts", exc, flush=True)
        else:
            if not (root / "meta.json").is_file():
                _publish(root / "meta.json", meta)
            print("SKIP verified frozen prompts", flush=True)
            return data
    torch.backends.mha.set_fastpath_enabled(False)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = frozen_text_model(model_path)
    original = model.config.vocab_size
    bind_tokens(tok, original)
    # Like Stage 0 V2, initialize the unseen start delimiter to the vocabulary mean.
    # Use inputs_embeds to avoid resizing either frozen vocabulary table.
    embedding = model.get_input_embeddings()
    mean = embedding.weight.mean(0, dtype=torch.float32).to(device=device, dtype=embedding.weight.dtype)
    model.to(device)
    vectors = {}
    for name in FT_TYPES:
        ids = torch.tensor([category_prefix(tok, name)], device=device)
        x = embedding(ids.clamp_max(original - 1))
        x[ids >= original] = mean
        states = model.model(inputs_embeds=x, use_cache=False).last_hidden_state
        vectors[name] = states[0, -1].cpu().clone()
    tmp = root / f".category_{os.getpid()}.partial"
    try:
        torch.save(vectors, tmp)
        data = load_categories(tmp, dim)
        os.replace(tmp, path)
        _publish(root / "meta.json", meta)
    finally:
        tmp.unlink(missing_ok=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=CATEGORY_DIR)
    parser.add_argument("--model-path", type=Path, default=default_qwen_path())
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    precompute(args.output_dir, args.model_path, args.device)
