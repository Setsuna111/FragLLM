"""One residue stream per protein, one independent mask per valid query."""
from collections import defaultdict
import math

import torch
from torch import nn
from torch.nn import functional as F

from .protein_sam_v2 import QKAttention, TwoWayBlock, decode_masks_to_spans, mask_losses, sinusoidal


class TwoWayBlockV3(TwoWayBlock):
    def __init__(self, hidden_size, num_heads, intermediate_size, dropout):
        super().__init__(hidden_size, num_heads, intermediate_size, dropout)
        self.p2p_norm = nn.LayerNorm(hidden_size)
        self.p2p_attn = QKAttention(hidden_size, num_heads, dropout)
        self.p2p_ffn_norm = nn.LayerNorm(hidden_size)
        self.p2p_ffn = nn.Sequential(nn.Linear(hidden_size, intermediate_size), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(intermediate_size, hidden_size),
                                     nn.Dropout(dropout))

    def forward(self, x, prompt, valid, keys, bg_token, query_mask):
        # QKAttention takes a keep mask (SDPA polarity), not a padding mask.
        keep = query_mask.unsqueeze(-1)
        safe = query_mask.clone()
        safe[:, 0] |= ~query_mask.any(1)
        h = self.p2p_norm(prompt)
        prompt = (prompt + self.drop(self.p2p_attn(h, h, h, key_mask=safe))) * keep
        prompt = (prompt + self.p2p_ffn(self.p2p_ffn_norm(prompt))) * keep
        q, kv = self.p2r_norm_q(prompt), self.p2r_norm_kv(x)
        prompt = (prompt + self.drop(self.p2r_attn(q, kv, kv, key_mask=keys))) * keep
        prompt = (prompt + self.prompt_ffn(self.prompt_ffn_norm(prompt))) * keep

        bg = bg_token.expand(len(x), 1, -1).to(prompt.dtype)
        memory = self.r2p_norm_kv(torch.cat((prompt, bg), dim=1))
        mem_keys = F.pad(query_mask, (0, 1), value=True)
        x = x + self.drop(self.r2p_attn(self.r2p_norm_q(x), memory, memory, key_mask=mem_keys))
        h = self.res_self_norm(x)
        x = x + self.drop(self.res_self_attn(h, h, h, key_mask=keys))
        x = x + self.res_ffn(self.res_ffn_norm(x))
        return x.masked_fill(~valid[..., None], 0), prompt


@torch.no_grad()
def match_targets(logits, labels, valid, query_mask, groups):
    """Pairwise V2 BCE + Dice without materializing [K,K,L]. Called outside autocast."""
    from scipy.optimize import linear_sum_assignment

    if len(groups) != len(logits):
        raise ValueError("expected match groups per protein")
    matched = labels.clone()
    for b, (row, active) in enumerate(zip(groups, query_mask.tolist())):
        indices = [i for i, flag in enumerate(active) if flag]
        if len(row) not in (len(active), len(indices)):
            raise ValueError("expected one group per query")
        buckets = defaultdict(list)
        for j, i in enumerate(indices):
            buckets[row[i if len(row) == len(active) else j]].append(i)
        for ids in buckets.values():
            if len(ids) < 2:
                continue
            z = logits[b, ids].float()
            y = labels[b, ids].float().masked_fill(~valid[b], 0)
            neg = valid[b].float() - y
            n, m = y.sum(1), neg.sum(1)
            bce = (F.softplus(-z) @ y.T) / n.clamp_min(1)
            bce += (F.softplus(z) @ neg.T) / m.clamp_min(1)
            bce /= 1. + (m > 0).float()
            probs = z.sigmoid() * valid[b]
            dice = 1. - (2 * (probs @ y.T) + 1.) / (probs.sum(1, keepdim=True) + n + 1.)
            _, cols = linear_sum_assignment((bce + dice).cpu().numpy())
            matched[b, ids] = labels[b, [ids[j] for j in cols]]
    return matched


class ProteinSAMV3(nn.Module):
    decode_masks_to_spans = staticmethod(decode_masks_to_spans)

    def __init__(self, esm_dim=2560, prompt_dim=4096, num_heads=8, num_layers=2,
                 intermediate_size=1280, dropout=.1):
        super().__init__()
        self.init_args = dict(esm_dim=esm_dim, prompt_dim=prompt_dim, num_heads=num_heads,
                              num_layers=num_layers, intermediate_size=intermediate_size, dropout=dropout)
        self.esm_norm = nn.LayerNorm(esm_dim)
        self.prompt_proj = nn.Sequential(nn.Linear(prompt_dim, esm_dim), nn.LayerNorm(esm_dim))
        self.pos_scale = nn.Parameter(torch.tensor(.5))
        self.order_scale = nn.Parameter(torch.tensor(.5))
        self.bg_token = nn.Parameter(torch.empty(1, 1, esm_dim))
        nn.init.normal_(self.bg_token, std=.02)
        self.layers = nn.ModuleList(TwoWayBlockV3(esm_dim, num_heads, intermediate_size, dropout)
                                    for _ in range(num_layers))
        self.head_dim = intermediate_size
        def head():
            return nn.Sequential(nn.LayerNorm(esm_dim), nn.Linear(esm_dim, intermediate_size),
                                 nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(intermediate_size, intermediate_size),
                                 nn.LayerNorm(intermediate_size))
        self.res_head, self.prompt_head = head(), head()
        self.mask_bias = nn.Parameter(torch.zeros(1))

    def save_model(self, path):
        torch.save(dict(init_args=self.init_args, model_state_dict=self.state_dict()), path)

    @classmethod
    def load_model(cls, path, map_location="cpu"):
        state = torch.load(path, map_location=map_location, weights_only=True)
        with torch.device("meta"):
            model = cls(**state["init_args"])
        model.load_state_dict(state["model_state_dict"], strict=True, assign=True)
        return model

    def forward(self, external_esm_embeddings, residue_attention_mask, external_prompt_embeddings,
                query_mask=None, residue_labels=None, match_groups=None, sample_weights=None):
        x, valid = external_esm_embeddings, residue_attention_mask.bool()
        p = external_prompt_embeddings
        if p.ndim == 2:
            p = p[:, None]
        if (x.ndim != 3 or valid.shape != x.shape[:2] or not x.size(1)
                or p.ndim != 3 or len(p) != len(x) or not p.size(1)):
            raise ValueError("expected [B,L,D], [B,L], [B,Q,H] with L,Q > 0")
        mask = (torch.ones(p.shape[:2], device=x.device, dtype=torch.bool)
                if query_mask is None else query_mask.bool())
        if mask.shape != p.shape[:2]:
            raise ValueError("expected query_mask [B,Q]")

        # A mask alone doesn't guarantee bitwise invariance: GEMM and SDPA
        # kernels can change with Q. Compact before even the first projection.
        counts = mask.sum(1)
        width = max(1, int(counts.max()))
        active = torch.arange(width, device=x.device) < counts[:, None]
        order = mask.long().argsort(dim=1, descending=True, stable=True)[:, :width]
        p = p.gather(1, order[..., None].expand(-1, -1, p.size(-1)))
        dtype = self.prompt_proj[0].weight.dtype
        p = self.prompt_proj(p.to(dtype).masked_fill(~active[..., None], 0))
        code = sinusoidal(width, x.size(2), x.device, p.dtype)
        p = (p + code * self.order_scale.to(p.dtype)) * active[..., None]
        pos = sinusoidal(x.size(1), x.size(2), x.device, dtype)
        x = self.esm_norm(x.to(dtype).masked_fill(~valid[..., None], 0)) + pos * self.pos_scale.to(dtype)
        x = x.masked_fill(~valid[..., None], 0)
        keys = valid.clone()
        keys[:, 0] |= ~valid.any(1)
        for block in self.layers:
            x, p = block(x, p, valid, keys, self.bg_token, active)
        res_h, prompt_h = self.res_head(x), self.prompt_head(p)
        with torch.autocast(device_type=x.device.type, enabled=False):
            score = torch.einsum("blh,bqh->bql", res_h.float(), prompt_h.float()) / math.sqrt(self.head_dim)
            keep = active[:, :, None] & valid[:, None, :]
            score = (score + self.mask_bias.float()).masked_fill(~keep, 0)
            def restore(value):
                return value.new_zeros(*mask.shape, x.size(1)).scatter(1, order[..., None].expand_as(value), value)
            logits = restore(score)
            probs = restore(score.sigmoid().masked_fill(~keep, 0))
            out = dict(mask_logits=logits, mask_probs=probs, mask_predictions=probs >= .5)
            if residue_labels is not None:
                labels = residue_labels.float()
                if labels.ndim == 2:
                    labels = labels[:, None]
                if labels.shape != logits.shape:
                    raise ValueError("expected labels [B,Q,L]")
                if match_groups is not None:
                    labels = match_targets(logits, labels, valid, mask, match_groups)
                weights = sample_weights
                if weights is not None:
                    if weights.shape == (len(x),):
                        weights = weights[:, None].expand_as(mask)
                    if weights.shape != mask.shape:
                        raise ValueError("expected weights [B] or [B,Q]")
                    weights = weights.float().masked_fill(~mask, 0)
                use = mask[..., None] & valid[:, None, :]
                out.update(mask_losses(logits.flatten(0, 1), labels.flatten(0, 1),
                                       use.flatten(0, 1), weights))
            return out
