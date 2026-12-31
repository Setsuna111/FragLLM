"""FragLLM v2: Qwen3.5 text backbone and residue-level grounding."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

from dataset.swissprot_v2_dataset import SPECIAL_TOKENS, bind_tokens
from model_grounding_segformer.protein_sam_v2 import ProteinSAMV2, decode_masks_to_spans
from model_grounding_segformer.protein_sam_v3 import ProteinSAMV3
from models.hierarchical_fragment_adapter import FRAGMENT_ADAPTER_ARCHS, HierarchicalFragmentAdapter


class _PartialTokenTable(nn.Module):
    """Keep the original storage, and allocate optimizer state only for new rows."""
    def __init__(self, weight, original):
        super().__init__()
        count = len(SPECIAL_TOKENS)
        if len(weight) not in (original, original + count):
            raise ValueError(f"unexpected vocabulary size {len(weight)} for base {original}")
        self.base_weight = nn.Parameter(weight.detach()[:original], requires_grad=False)
        if len(weight) == original:
            mean = self.base_weight.mean(0, dtype=torch.float32)
            extra = weight.new_empty(count, weight.size(1)).normal_(std=.02)
            extra.add_(mean.to(weight))
        else:
            # Rebinding a standalone export must retain the already learned rows.
            extra = weight.detach()[original:].clone()
        self.extra_weight = nn.Parameter(extra)


class PartialTrainableEmbedding(_PartialTokenTable):
    def __init__(self, weight, original, padding_idx=None):
        super().__init__(weight, original)
        self.padding_idx = padding_idx
        self.num_embeddings = original + len(self.extra_weight)
        self.embedding_dim = weight.size(1)

    def forward(self, ids):
        n = self.base_weight.size(0)
        base = F.embedding(ids.clamp_max(n - 1), self.base_weight, self.padding_idx)
        extra = F.embedding((ids - n).clamp_min(0), self.extra_weight)
        return torch.where((ids < n).unsqueeze(-1), base, extra)

    @torch.no_grad()
    def to_standard_embedding(self):
        weight = torch.cat((self.base_weight, self.extra_weight))
        return nn.Embedding.from_pretrained(weight, freeze=True, padding_idx=self.padding_idx)


class PartialTrainableLMHead(_PartialTokenTable):
    def __init__(self, weight, original):
        super().__init__(weight, original)
        self.in_features = weight.size(1)
        self.out_features = original + len(self.extra_weight)

    def forward(self, h):
        return torch.cat((F.linear(h, self.base_weight), F.linear(h, self.extra_weight)), dim=-1)

    @torch.no_grad()
    def to_standard_linear(self):
        head = nn.Linear(self.in_features, self.out_features, bias=False, device="meta")
        head.weight = nn.Parameter(torch.cat((self.base_weight, self.extra_weight)), requires_grad=False)
        return head


class ModalityAdapterV2(nn.Sequential):
    def __init__(self, protein_emb_dim=2560, intermediate_dim=2048, text_emb_dim=4096,
                 dropout_rate=.1):
        super().__init__(nn.Linear(protein_emb_dim, intermediate_dim), nn.GELU(),
                         nn.Dropout(dropout_rate), nn.Linear(intermediate_dim, text_emb_dim))

    def forward(self, x):
        return F.normalize(super().forward(x), dim=-1, eps=1e-8)


class ProteinQwen35Config(Qwen3_5TextConfig):
    model_type = "protein_qwen35"

    def __init__(self, esm_dim=2560, adapter_dim=2048, adapter_dropout=.1,
                 sam_intermediate=1280, protein_heads=8, ce_loss_weight=1.,
                 position_loss_weight=5., fragment_adapter_arch="default",
                 disjoint_mask_repulsion: float = 0.0, architecture_version: str = "v2", **kwargs):
        if architecture_version not in ("v2", "v3"):
            raise ValueError(f"Invalid architecture_version: {architecture_version!r}")
        if fragment_adapter_arch not in FRAGMENT_ADAPTER_ARCHS:
            raise ValueError(f"Invalid fragment_adapter_arch: {fragment_adapter_arch!r}")
        kwargs.pop("model_type", None)
        super().__init__(**kwargs)
        self.esm_dim, self.adapter_dim = esm_dim, adapter_dim
        self.adapter_dropout, self.sam_intermediate = adapter_dropout, sam_intermediate
        self.architecture_version = architecture_version
        self.protein_heads = protein_heads
        self.fragment_adapter_arch = fragment_adapter_arch
        self.ce_loss_weight, self.position_loss_weight = ce_loss_weight, position_loss_weight
        self.disjoint_mask_repulsion = disjoint_mask_repulsion


def _disjoint_mask_repulsion(mask_probs, truth, valid, counts, pos):
    """Mean soft Dice over all disjoint, nonempty within-protein pairs in this batch."""
    # nonzero() and boolean indexing enumerate rows in batch order, just like
    # the stacked targets. Split by the checked counts without syncing CUDA.
    total, pairs = pos * 0., pos.new_zeros((), dtype=torch.long)
    with torch.autocast(device_type=mask_probs.device.type, enabled=False):
        start = 0
        for b, count in enumerate(counts):
            idx = slice(start, start + count)
            start += count
            if count < 2:
                continue
            v = valid[b].bool()
            p = mask_probs[idx].float() * v
            t = (truth[idx] > .5) & v
            has_pos = t.any(dim=1)
            binary = t.float()
            disjoint = ((binary @ binary.T) == 0) & has_pos[:, None] & has_pos[None, :]
            disjoint = disjoint.triu(diagonal=1)
            mass = p.sum(-1, keepdim=True)
            overlap = 2. * (p @ p.T) / (mass + mass.T + 1e-6)
            total = total + overlap.masked_fill(~disjoint, 0.).sum()
            pairs = pairs + disjoint.sum()
    return total / pairs.clamp_min(1)


def text_config(path):
    cfg = json.loads((Path(path) / "config.json").read_bytes())
    return cfg["text_config"]


def _text_key(key):
    if key.startswith("model.language_model."):
        return "model." + key.removeprefix("model.language_model.")
    if key == "lm_head.weight":
        return key
    return None


def load_text_weights(model, root, dtype, allow_missing_keys=False):
    """Install only text tensors, one shard at a time. No visual/MTP materialization."""
    root = Path(root)
    index = root / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_bytes())["weight_map"]
        files = sorted({f for k, f in mapping.items() if _text_key(k)})
    else:
        files = ["model.safetensors"]
    expected = {k for k in model.state_dict() if k.startswith(("model.", "lm_head."))}
    seen = set()
    for file in files:
        with safe_open(root / file, framework="pt", device="cpu") as reader:
            tensors = {}
            for key in reader.keys():
                dest = _text_key(key)
                if dest is None:
                    continue
                if dest not in expected or dest in seen:
                    raise ValueError(f"unexpected or duplicate text key {key}")
                tensors[dest] = reader.get_tensor(key).to(dtype=dtype)
                seen.add(dest)
            model.load_state_dict(tensors, strict=False, assign=True)
    missing = sorted(expected - seen)
    if not allow_missing_keys and missing:
        raise AssertionError(f"missing_keys={missing}")
    model.missing_keys = missing
    return model


def frozen_text_model(path, dtype=torch.bfloat16):
    from accelerate import init_empty_weights
    with init_empty_weights(include_buffers=False):
        model = Qwen3_5ForCausalLM(Qwen3_5TextConfig.from_dict(text_config(path)))
    return load_text_weights(model, path, dtype).requires_grad_(False).eval()


class ProteinQwen35ForCausalLM(Qwen3_5ForCausalLM):
    config_class = ProteinQwen35Config
    extra_modules = ("modality_adapter", "fragment_adapter", "protein_sam")
    accepts_loss_kwargs = False

    def __init__(self, config, empty_backbone=False):
        if empty_backbone:
            from accelerate import init_empty_weights
            with init_empty_weights(include_buffers=False):
                super().__init__(config)
        else:
            super().__init__(config)
        d, h = config.esm_dim, config.hidden_size
        self.modality_adapter = ModalityAdapterV2(d, config.adapter_dim, h, config.adapter_dropout)
        if config.architecture_version == "v3":
            self.extra_modules = ("modality_adapter", "region_pool_adapter", "protein_sam")
            self.fragment_adapter = None
            self.region_mask_emb = nn.Parameter(torch.zeros(h))
            self.region_pool_adapter = ModalityAdapterV2(d, config.adapter_dim, h, config.adapter_dropout)
            self.protein_sam = ProteinSAMV3(d, h, config.protein_heads, 2, config.sam_intermediate)
            return
        self.fragment_adapter = HierarchicalFragmentAdapter(
            d, h, 4, config.protein_heads, 2, .1, arch=config.fragment_adapter_arch)
        self.protein_sam = ProteinSAMV2(d, h, config.protein_heads, 2, config.sam_intermediate)

    @classmethod
    def from_qwen35_pretrained(cls, model_path, tokenizer=None, dtype=torch.bfloat16,
                               allow_missing_keys=False, **overrides):
        cfg = ProteinQwen35Config(**{**text_config(model_path), **overrides})
        model = cls(cfg, empty_backbone=not allow_missing_keys)
        load_text_weights(model, model_path, dtype, allow_missing_keys)
        # RoPE frequencies are non-persistent buffers. A standalone reload
        # regenerates them in fp32, so preserve the original values across
        # the weight cast (upcasting already rounded bf16 frequencies is lossy).
        rotary = model.model.rotary_emb
        frequencies = rotary.inv_freq, rotary.original_inv_freq
        model.to(dtype=dtype)
        rotary.inv_freq, rotary.original_inv_freq = frequencies
        if tokenizer is not None:
            model.bind_special_tokens(tokenizer)
        return model

    @property
    def protein_adapter(self):
        # Keep one registered module and the original serialized prefix.
        return self.modality_adapter

    @property
    def token_tables(self):
        """Only the new rows. On a collapsed export return writable views for restoration."""
        if isinstance(self.model.embed_tokens, PartialTrainableEmbedding):
            return self.model.embed_tokens.extra_weight, self.lm_head.extra_weight
        n = self.config.orig_vocab_size
        return self.model.embed_tokens.weight[n:], self.lm_head.weight[n:]

    @torch.no_grad()
    def bind_special_tokens(self, tokenizer):
        cfg = self.config
        if cfg.tie_word_embeddings:
            raise ValueError("requires untied embeddings")
        original = getattr(cfg, "orig_vocab_size", cfg.vocab_size)
        ids = bind_tokens(tokenizer, original)
        if isinstance(self.model.embed_tokens, nn.Embedding):
            self.model.embed_tokens = PartialTrainableEmbedding(
                self.model.embed_tokens.weight, original, tokenizer.pad_token_id)
            self.lm_head = PartialTrainableLMHead(self.lm_head.weight, original)
        cfg.orig_vocab_size = original
        self.model.vocab_size = self.vocab_size = cfg.vocab_size = original + len(ids)
        for name, idx in zip(SPECIAL_TOKENS, ids):
            setattr(cfg, name.strip("<>") + "_id", idx)
        cfg.pad_token_id = self.generation_config.pad_token_id = tokenizer.pad_token_id
        self.generation_config.eos_token_id = list(dict.fromkeys(
            [tokenizer.eos_token_id, tokenizer.pad_token_id]))
        self.enable_token_gradients()

    def enable_token_gradients(self):
        for table in (self.model.embed_tokens, self.lm_head):
            if not isinstance(table, _PartialTokenTable):
                raise RuntimeError("bind_special_tokens must precede training")
            table.base_weight.requires_grad_(False)
            table.extra_weight.requires_grad_(True)

    @torch.no_grad()
    def collapse_token_tables(self):
        """Restore standard Transformers parameter names for inference-only export."""
        if isinstance(self.model.embed_tokens, PartialTrainableEmbedding):
            self.model.embed_tokens = self.model.embed_tokens.to_standard_embedding()
            self.lm_head = self.lm_head.to_standard_linear()
        return self

    def extract_non_lora_state_dict(self):
        result = {}
        if self.config.architecture_version == "v3":
            result["region_mask_emb"] = self.region_mask_emb.detach().cpu().clone()
        for name, w in zip(("embed_tokens", "lm_head"), self.token_tables):
            # Clone slices: torch.save otherwise serializes the full underlying storage.
            result[name + ".new_rows"] = w.detach().to("cpu", copy=True)
        for name in self.extra_modules:
            for k, v in getattr(self, name).state_dict().items():
                result[f"{name}.{k}"] = v.detach().cpu()
        return result

    @torch.no_grad()
    def load_non_lora(self, state):
        state = dict(state)
        if self.config.architecture_version == "v3":
            highlight = state.pop("region_mask_emb")
            if highlight.shape != self.region_mask_emb.shape:
                raise ValueError("invalid region_mask_emb")
            self.region_mask_emb.copy_(highlight)
        for name, w in zip(("embed_tokens", "lm_head"), self.token_tables):
            rows = state.pop(name + ".new_rows")
            assert rows.shape == (5, self.config.hidden_size)
            w.copy_(rows)
        for name in self.extra_modules:
            prefix = name + "."
            weights = {k[len(prefix):]: state.pop(k) for k in list(state) if k.startswith(prefix)}
            getattr(self, name).load_state_dict(weights, strict=True)
        if state:
            raise ValueError(f"unexpected non-LoRA keys: {list(state)}")

    def multimodal_embeddings(self, ids, features, mask, refs=None):
        cfg = self.config
        embed = self.model.embed_tokens(ids)
        valid = mask.bool()
        assert features.shape[:2] == mask.shape and len(ids) == len(features)
        lengths = valid.sum(1)
        assert torch.equal(valid, torch.arange(mask.size(1), device=mask.device) < lengths[:, None])
        seq_slots = ids == cfg.protein_seq_id
        assert torch.equal(seq_slots.sum(1), lengths) and (lengths > 0).all(), "protein_seq slots"
        x = features.to(self.modality_adapter[0].weight.dtype)
        embed[seq_slots] = self.modality_adapter(x[valid]).to(embed.dtype)
        refs = [None] * len(ids) if refs is None else refs
        assert len(refs) == len(ids)
        region = ids == cfg.region_feat_id
        if cfg.architecture_version == "v3":
            expected = lengths.new_tensor([int(r is not None) for r in refs])
            assert torch.equal(region.sum(1), expected), "region_feat slots"
            pooled = []
            for i, (ref, width) in enumerate(zip(refs, lengths.tolist())):
                if ref is None:
                    continue
                if len(ref) == 2 and isinstance(ref[0], int):
                    ref = [ref]
                if not ref:
                    raise ValueError("empty region")
                fg = torch.zeros(width, dtype=torch.bool, device=x.device)
                for a, b in ref:
                    if not 0 <= a < b <= width:
                        raise ValueError((a, b, width))
                    fg[a:b] = True
                slots = seq_slots[i].nonzero().flatten()[fg]
                embed[i, slots] = embed[i, slots] + self.region_mask_emb.to(embed.dtype)
                pooled.append(features[i, :width][fg].float().mean(0))
            if pooled:
                means = torch.stack(pooled).to(self.region_pool_adapter[0].weight.dtype)
                embed[region] = self.region_pool_adapter(means).to(embed.dtype)
            elif torch.is_grad_enabled():
                dummy = self.region_pool_adapter(x.new_zeros((1, x.size(-1))))
                embed = embed + 0. * (dummy.sum() + self.region_mask_emb.sum()).to(embed.dtype)
            return embed
        expected = region.new_tensor([4 if ref is not None else 0 for ref in refs], dtype=torch.long)
        assert torch.equal(region.sum(1), expected), "region_feat slots"
        for i, ref in enumerate(refs):
            if ref is not None:
                embed[i, region[i]] = self.fragment_adapter(x[i, valid[i]], ref).to(embed.dtype)
        if all(r is None for r in refs) and torch.is_grad_enabled():
            dummy = self.fragment_adapter(x.new_zeros((4, x.size(-1))), (0, 1))
            embed = embed + 0. * dummy.sum()
        return embed

    def _packed_sam(self, features, valid, prompts, counts, targets=None, groups=None):
        """Pack in protein/marker order, keeping only proteins with positive queries."""
        rows = [i for i, count in enumerate(counts) if count]
        sizes = [counts[i] for i in rows]
        packed = nn.utils.rnn.pad_sequence(prompts.split(sizes), batch_first=True)
        lengths = torch.tensor(sizes, device=features.device)
        keep = torch.arange(max(sizes), device=features.device) < lengths[:, None]
        options = {}
        if targets is not None:
            labels = torch.zeros((*keep.shape, valid.size(1)), device=valid.device, dtype=torch.bool)
            lengths = valid.sum(1).tolist()
            for i, b in enumerate(rows):
                assert all(len(t) == lengths[b] for t in targets[b]), "target length"
                labels[i, :sizes[i], :lengths[b]] = torch.stack(targets[b]).to(valid.device)
            options.update(residue_labels=labels, match_groups=None if groups is None else [groups[b] for b in rows])
        out = self.protein_sam(features[rows], valid[rows], packed, query_mask=keep, **options)
        out["mask_probs"] = out["mask_probs"][keep]
        if targets is not None:
            out["truth"] = labels[keep]
        return out

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0,
                protein_features=None, protein_attention_mask=None, position_refs=None,
                target_masks=None, window_start=None, past_key_values=None, match_groups=None, **kwargs):
        if cache is None:
            cache = past_key_values
        if protein_features is None:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask,
                                   position_ids=position_ids, cache=cache, inputs_embeds=inputs_embeds,
                                   labels=labels, use_cache=use_cache, logits_to_keep=logits_to_keep, **kwargs)
        x = self.multimodal_embeddings(input_ids, protein_features, protein_attention_mask, position_refs)
        if labels is None:
            return super().forward(inputs_embeds=x, attention_mask=attention_mask, cache=cache,
                                   position_ids=position_ids, use_cache=use_cache,
                                   logits_to_keep=logits_to_keep, **kwargs)
        kwargs.pop("num_items_in_batch", None)
        kwargs.pop("return_dict", None)
        hidden = self.model(inputs_embeds=x, attention_mask=attention_mask, position_ids=position_ids,
                            use_cache=False, return_dict=True, **kwargs).last_hidden_state
        y, h = labels[:, 1:], hidden[:, :-1]
        supervised = y != -100
        # Avoid projecting thousands of ignored protein slots into the 248k vocabulary.
        logits = self.lm_head(h[supervised])
        ce = F.cross_entropy(logits.float(), y[supervised]) if logits.numel() else logits.sum()
        which = y == self.config.frag_position_id
        if target_masks is None:
            target_masks = [[] for _ in range(len(x))]
        counts = [len(t) for t in target_masks]
        assert which.sum(1).tolist() == counts, "frag_position/target mismatch"
        rows = which.nonzero()[:, 0]
        if len(rows) and self.config.architecture_version == "v3":
            sam = self._packed_sam(protein_features, protein_attention_mask, h[which],
                                   counts, target_masks, match_groups)
            pos, truth_stack = sam["loss"], sam["truth"]
        elif len(rows):
            width = protein_attention_mask.size(1)
            truth = []
            sizes = protein_attention_mask.sum(1).tolist()
            for n, masks in zip(sizes, target_masks):
                for m in masks:
                    assert len(m) == n
                    truth.append(F.pad(m.to(x.device), (0, width - n)))
            truth_stack = torch.stack(truth)
            sam = self.protein_sam(protein_features[rows], protein_attention_mask[rows],
                                   h[which], truth_stack)
            pos = sam["loss"]
        else:
            dummy = self.protein_sam(protein_features[:1, :1], protein_attention_mask[:1, :1],
                                     hidden[:1, 0])
            pos = dummy["mask_logits"].float().sum() * 0.
        loss = self.config.ce_loss_weight * ce + self.config.position_loss_weight * pos
        strength = getattr(self.config, "disjoint_mask_repulsion", 0.)
        repulsion = pos.detach() * 0.
        if self.training and strength > 0 and len(rows) > 1:
            repulsion = _disjoint_mask_repulsion(sam["mask_probs"], truth_stack,
                                                 protein_attention_mask, counts, pos)
            loss = loss + strength * repulsion
        out = CausalLMOutputWithPast(loss=loss, logits=logits)
        out["ce_loss"], out["position_loss"] = ce, pos
        out["repulsion_loss"] = repulsion
        return out

    @torch.no_grad()
    def generate_with_grounding(self, tokenizer, input_ids, protein_features, protein_attention_mask,
                                attention_mask=None, position_refs=None, window_start=None,
                                threshold=.5, **kwargs):
        if kwargs.get("num_beams", 1) != 1 or kwargs.get("num_return_sequences", 1) != 1:
            raise ValueError("grounding supports a single decoding path per sample")
        x = self.multimodal_embeddings(input_ids, protein_features, protein_attention_mask, position_refs)
        results = [[] for _ in range(len(x))]
        if kwargs.get("max_new_tokens") == 0:
            return dict(generated_texts=[""] * len(x), per_sample_masks=results)
        steps = []

        def capture_last_token(module, inputs, output):
            # A detached slice alone would pin the entire prefill allocation.
            last = output[:, -1].detach()
            steps.append(last.clone() if output.size(1) > 1 else last)

        kwargs.update(output_hidden_states=False, return_dict_in_generate=True)
        text_only = (self.config.architecture_version == "v3" and position_refs is not None
                     and all(ref is not None for ref in position_refs))
        handle = None if text_only else self.model.norm.register_forward_hook(capture_last_token)
        try:
            ids = super().generate(inputs_embeds=x, attention_mask=attention_mask, **kwargs).sequences
        finally:
            if handle is not None:
                handle.remove()
        if not ids.size(1):
            return dict(generated_texts=[""] * len(x), per_sample_masks=results)
        if not text_only and len(steps) != ids.size(1):
            raise RuntimeError(f"Expected one norm output per generated token, got {len(steps)} for {ids.size(1)}")

        # Keep the first EOS in the decoded text, just like unbatched generate.
        # Inspect token IDs before decoding so padding/noise can never add SAM slots.
        eos = getattr(kwargs.get("generation_config"), "eos_token_id", None)
        if eos is None:
            eos = self.generation_config.eos_token_id
        eos = kwargs.get("eos_token_id", eos)
        stops = set(torch.as_tensor(eos).reshape(-1).tolist()) if eos is not None else set()
        if len(x) > 1:
            # Match the inference script even if a custom config omits a stop.
            stops.update(getattr(tokenizer, key, None) for key in ("eos_token_id", "pad_token_id"))
        sequences = ids.tolist()
        rows, prompts = [], []
        for b, tokens in enumerate(sequences):
            for i, token in enumerate(tokens):
                if token in stops:
                    del tokens[i + 1:]
                    break
                if (token == self.config.frag_position_id and
                        (self.config.architecture_version == "v2" or position_refs is None or position_refs[b] is None)):
                    rows.append(b)
                    prompts.append(steps[i][b])
        texts = tokenizer.batch_decode(sequences, skip_special_tokens=False)
        if rows:
            valid = protein_attention_mask[rows].bool()
            if self.config.architecture_version == "v3":
                counts = [rows.count(b) for b in range(len(x))]
                probs = self._packed_sam(protein_features, protein_attention_mask,
                                         torch.stack(prompts), counts)["mask_probs"]
            else:
                probs = self.protein_sam(protein_features[rows], valid, torch.stack(prompts))["mask_probs"]
            spans = decode_masks_to_spans(probs, valid, threshold)
            for i, b in enumerate(rows):
                offset = int(window_start[b]) if window_start is not None else 0
                p = probs[i, valid[i]]
                binary = torch.zeros_like(p, dtype=torch.bool)
                for s, e in spans[i]:
                    binary[s:e] = True
                results[b].append(dict(probs=p, mask=binary, spans=spans[i],
                                       absolute_spans=[(s + offset, e + offset) for s, e in spans[i]]))
        return dict(generated_texts=texts, per_sample_masks=results)
