"""Frozen ESM-2 offline extraction. Launch one process per shard rank."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dataset.swissprot_v2_dataset import DATA, ESM, default_data_dir, default_esm_path
from models.esm_feature_store import ESMFeatureStoreWriter


def window_starts(length, width):
    if length <= 0 or width < 2:
        raise ValueError("empty sequence or window < 2")
    if length <= width:
        return [0]
    return [*range(0, length - width, width // 2), length - width]


@torch.inference_mode()
def extract_sequence(sequence, tokenizer, model, window_size=2048):
    length = len(sequence)
    starts = window_starts(length, window_size)
    for i, left in enumerate(starts):
        chunk = sequence[left:left + window_size]
        batch = tokenizer(chunk, return_tensors="pt", truncation=False,
                          return_special_tokens_mask=True)
        special = batch.pop("special_tokens_mask").bool()
        valid = batch["attention_mask"].bool() & ~special
        if valid.sum().item() != len(chunk):
            raise ValueError("ESM tokenizer failed 1:1 residue alignment")
        batch = {k: v.to(model.device) for k, v in batch.items()}
        x = model(**batch).last_hidden_state[valid.to(model.device)]
        if len(starts) == 1:
            return x.to(torch.bfloat16)
        if i == 0:
            acc = x.new_zeros((length, x.shape[-1]), dtype=torch.float32)
            norm = acc.new_zeros((length, 1))
            ramp = torch.arange(window_size, device=x.device, dtype=torch.float32)
            triangle = torch.minimum(ramp, ramp.flip(0))
            triangle = .05 + .95 * triangle / triangle.max().clamp_min(1)
        w = triangle.clone()
        if left == 0:
            w[:window_size // 2] = 1
        if left + window_size == length:
            w[window_size // 2:] = 1
        acc[left:left + window_size].addcmul_(x.float(), w[:, None])
        norm[left:left + window_size] += w[:, None]
    return (acc / norm).to(torch.bfloat16)


def extract(rows, output, model_path=None, window_size=2048, rank=0, world=1,
            device="cuda"):
    from transformers import AutoTokenizer, EsmModel

    if not 0 <= rank < world:
        raise ValueError("expected 0 <= shard_rank < num_shards")
    if model_path is None:
        model_path = default_esm_path()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = EsmModel.from_pretrained(model_path, add_pooling_layer=False,
                                     dtype=torch.bfloat16, local_files_only=True)
    model.requires_grad_(False).eval().to(device)
    with ESMFeatureStoreWriter(output, model.config.hidden_size, window_size,
                               Path(model_path).name, shard_rank=rank, num_shards=world) as out:
        for i, row in enumerate(rows):
            if i % world != rank or row["uid"] in out.records:
                continue
            x = extract_sequence(row["sequence"], tokenizer, model, window_size)
            if len(x) != row["length"] or not torch.isfinite(x).all():
                raise ValueError(row["uid"])
            out.write(row["uid"], x)


def sequences(root=None):
    if root is None:
        root = default_data_dir()
    with gzip.open(Path(root) / "sequences.jsonl.gz") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] in ("train", "val") and not row.get("is_temporal_new"):
                yield row


def main():
    from itertools import islice
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--model-path", type=Path, default=default_esm_path())
    p.add_argument("--output-dir", required=True)
    p.add_argument("--window-size", type=int, default=2048)
    p.add_argument("--shard-rank", type=int, default=int(os.getenv("RANK", 0)))
    p.add_argument("--num-shards", type=int, default=int(os.getenv("WORLD_SIZE", 1)))
    p.add_argument("--max-proteins", type=int)
    p.add_argument("--device", default="cuda:" + os.getenv("LOCAL_RANK", "0"))
    a = p.parse_args()
    extract(islice(sequences(a.data_dir), a.max_proteins), a.output_dir, a.model_path,
            a.window_size, a.shard_rank, a.num_shards, a.device)


if __name__ == "__main__":
    main()
