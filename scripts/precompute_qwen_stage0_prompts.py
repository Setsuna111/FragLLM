"""Deduplicate frozen Qwen text prompts for the two sources of Stage 0 supervision."""
import argparse
import hashlib
import os
from itertools import islice
from pathlib import Path
import sys

import torch
from torch.nn.utils.rnn import pad_sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dataset.swissprot_v2_dataset import (DATA, QWEN, default_data_dir, default_qwen_path,
                                         DISCOVER, bind_tokens, chat_prefix,
                                         discovery_entry, encode, grounding_answer, task_rows)
from models.esm_feature_store import ESMFeatureStoreWriter
from models.protein_qwen35 import frozen_text_model


def prompt_text(row):
    return row.get("grounding_query") or row["referring_description"]


def prompt_key(row):
    return hashlib.sha256((row["task"] + "\n" + prompt_text(row)).encode()).hexdigest()


def prompt_ids(tokenizer, row):
    # Single-instance text-only analogue of Stage 2. Stop immediately BEFORE
    # the location token so the last state predicts it. No target coordinates.
    if row["task"] == "grounding":
        user = row["grounding_query"]
        answer = grounding_answer(1)
    else:
        user = DISCOVER
        answer = discovery_entry(1, row["referring_description"])
    prefix = encode(tokenizer, answer)
    return chat_prefix(tokenizer, user) + prefix[:prefix.index(tokenizer.convert_tokens_to_ids("<frag_position>"))]


def source_rows(root):
    for split in ("train", "val"):
        for task in ("grounding", "referring"):
            yield from task_rows(root, split, task)


@torch.inference_mode()
def precompute(rows, output_dir, model_path=None, batch_size=16, max_samples=None, device="cuda",
               shard_rank=0, num_shards=1):
    from transformers import AutoTokenizer

    if not 0 <= shard_rank < num_shards:
        raise ValueError("expected 0 <= shard_rank < num_shards")

    if model_path is None:
        model_path = default_qwen_path()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = frozen_text_model(model_path)
    original = model.config.vocab_size
    bind_tokens(tok, original)
    # Stage 0 has no learned special rows. Use the mean for the region delimiter.
    model.resize_token_embeddings(original + 5, mean_resizing=False)
    emb = model.get_input_embeddings().weight
    emb[original:].copy_(emb[:original].mean(0, dtype=torch.float32))
    model.requires_grad_(False).eval().to(device)

    def encode_batch(batch):
        seqs = [torch.tensor(prompt_ids(tok, r)) for r in batch.values()]
        ids = pad_sequence(seqs, batch_first=True, padding_value=tok.pad_token_id).to(device)
        lengths = torch.tensor(list(map(len, seqs)), device=device)
        mask = torch.arange(ids.size(1), device=device) < lengths[:, None]
        h = model.model(input_ids=ids, attention_mask=mask.long(), use_cache=False).last_hidden_state
        return h[torch.arange(len(batch), device=device), lengths - 1].cpu()

    with ESMFeatureStoreWriter(output_dir, model.config.hidden_size, 1,
                               f"{Path(model_path).name}:pre-location-v1",
                               shard_rank=shard_rank, num_shards=num_shards, flush_every=8192) as store:
        pending = {}
        def flush():
            if pending:
                for key, vec in zip(pending, encode_batch(pending)):
                    if not torch.isfinite(vec).all():
                        raise ValueError(key)
                    store.write(key, vec[None])
                pending.clear()

        for row in islice(rows, max_samples):
            if row["split"] not in ("train", "val") or row.get("is_temporal_new"):
                raise ValueError(row["split"])
            key = prompt_key(row)
            # Repeated prompts across proteins and splits must share one writer.
            if int(key[:16], 16) % num_shards != shard_rank:
                continue
            if key not in store.records:
                pending[key] = row
            if len(pending) == batch_size:
                flush()
        flush()
        return len(store.records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--model-path", type=Path, default=default_qwen_path())
    p.add_argument("--output-dir", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-samples", type=int)
    p.add_argument("--shard-rank", type=int, default=int(os.getenv("RANK", 0)))
    p.add_argument("--num-shards", type=int, default=int(os.getenv("WORLD_SIZE", 1)))
    p.add_argument("--device", default="cuda:" + os.getenv("LOCAL_RANK", "0"))
    a = p.parse_args()
    print("unique prompts", precompute(source_rows(a.data_dir), a.output_dir,
                                        a.model_path, a.batch_size, a.max_samples, a.device,
                                        shard_rank=a.shard_rank, num_shards=a.num_shards))


if __name__ == "__main__":
    main()
