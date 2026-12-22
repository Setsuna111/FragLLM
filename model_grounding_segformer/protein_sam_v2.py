"""Prompt-conditioned residue segmentation on pure (no special token) ESM rows."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def decode_masks_to_spans(mask_probs, residue_attention_mask, threshold=.5,
                          close_long_gap=1, long_component_min_len=15):
    valid = residue_attention_mask.bool()
    if mask_probs.shape != valid.shape or valid.ndim != 2:
        raise ValueError("expected probabilities and mask [B,L]")
    pred = ((mask_probs >= threshold) & valid).cpu()
    result = []
    for row, keep in zip(pred, valid.cpu()):
        edges = F.pad(row.int(), (1, 1)).diff().nonzero().flatten().tolist()
        spans = []
        for a, b in zip(edges[::2], edges[1::2]):
            if spans:
                s, e = spans[-1]
                if (min(e - s, b - a) >= long_component_min_len
                        and a - e <= close_long_gap and keep[e:a].all()):
                    spans[-1] = (s, b)
                    continue
            spans.append((a, b))
        result.append(spans)
    return result


def mask_losses(logits, labels, valid, sample_weights=None):
    """Compute in fp32. Empty and all-negative rows have zero contribution."""
    if logits.shape != labels.shape or logits.shape != valid.shape:
        raise ValueError("mask shapes must agree")
    valid = valid.bool()
    z = logits.float().masked_fill(~valid, 0)
    y = labels.float().masked_fill(~valid, 0)
    v = valid.float()
    positives = (v * y).sum(1)
    negatives = (v * (1. - y)).sum(1)
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    pos_loss = (bce * v * y).sum(1) / positives.clamp_min(1.)
    neg_loss = (bce * v * (1. - y)).sum(1) / negatives.clamp_min(1.)
    has_neg = (negatives > 0).float()
    bal_bce_per = (pos_loss + has_neg * neg_loss) / (1. + has_neg)

    p = z.sigmoid() * v
    inter = (p * y).sum(1)
    dice_per = 1. - (2. * inter + 1.) / (p.sum(1) + positives + 1.)
    weights = (positives > 0).float()
    if sample_weights is not None:
        weights = weights * sample_weights.to(weights).reshape_as(weights)
    weights = weights / weights.sum().clamp_min(1e-12)
    bal_bce = (weights * bal_bce_per).sum()
    dice = (weights * dice_per).sum()
    return dict(loss=.5 * (bal_bce + dice), balanced_bce_loss=bal_bce, dice_loss=dice)


def sinusoidal(length, dim, device, dtype):
    scale = torch.arange(0, dim, 2, device=device, dtype=torch.float32)
    phase = torch.arange(length, device=device)[:, None] * torch.exp(-math.log(10000) * scale / dim)
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(1)[:, :dim].to(dtype)


class QKAttention(nn.Module):
    """Normalize projected queries and keys within each head before the dot product."""
    def __init__(self, hidden_size, num_heads, dropout):
        super().__init__()
        if hidden_size <= 0 or num_heads <= 0 or hidden_size % num_heads:
            raise ValueError("hidden_size must be a positive multiple of num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, query, key, value, key_mask=None):
        heads = (self.num_heads, self.head_dim)
        q = self.q_proj(query).unflatten(-1, heads).transpose(1, 2)
        k = self.k_proj(key).unflatten(-1, heads).transpose(1, 2)
        v = self.v_proj(value).unflatten(-1, heads).transpose(1, 2)
        # SDPA uses True for keys that participate in attention.
        attn_mask = None if key_mask is None else key_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(
            self.q_norm(q), self.k_norm(k), v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0)
        return self.out_proj(out.transpose(1, 2).flatten(2))


class TwoWayBlock(nn.Module):
    """Update the prompt from residues, then let each residue attend to prompt and background."""
    def __init__(self, hidden_size, num_heads, intermediate_size, dropout):
        super().__init__()

        def attention():
            return QKAttention(hidden_size, num_heads, dropout)

        def ffn():
            return nn.Sequential(nn.Linear(hidden_size, intermediate_size), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(intermediate_size, hidden_size),
                                 nn.Dropout(dropout))

        self.drop = nn.Dropout(dropout)
        self.p2r_norm_q = nn.LayerNorm(hidden_size)
        self.p2r_norm_kv = nn.LayerNorm(hidden_size)
        self.p2r_attn = attention()
        self.prompt_ffn_norm = nn.LayerNorm(hidden_size)
        self.prompt_ffn = ffn()
        self.r2p_norm_q = nn.LayerNorm(hidden_size)
        self.r2p_norm_kv = nn.LayerNorm(hidden_size)
        self.r2p_attn = attention()
        self.res_self_norm = nn.LayerNorm(hidden_size)
        self.res_self_attn = attention()
        self.res_ffn_norm = nn.LayerNorm(hidden_size)
        self.res_ffn = ffn()

    def forward(self, x, prompt, valid, keys, bg_token):
        q = self.p2r_norm_q(prompt)
        kv = self.p2r_norm_kv(x)
        prompt = prompt + self.drop(self.p2r_attn(q, kv, kv, key_mask=keys))
        prompt = prompt + self.prompt_ffn(self.prompt_ffn_norm(prompt))

        bg = bg_token.expand(x.size(0), 1, -1).to(prompt.dtype)
        mem = torch.cat([prompt, bg], dim=1)
        q = self.r2p_norm_q(x)
        kv = self.r2p_norm_kv(mem)
        x = x + self.drop(self.r2p_attn(q, kv, kv))

        h = self.res_self_norm(x)
        x = x + self.drop(self.res_self_attn(h, h, h, key_mask=keys))
        x = x + self.res_ffn(self.res_ffn_norm(x))
        return x.masked_fill(~valid[..., None], 0), prompt


class PositionDecoderV2(nn.Module):
    def __init__(self, hidden_size=2560, num_heads=8, num_layers=2,
                 intermediate_size=1280, dropout=.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TwoWayBlock(hidden_size, num_heads, intermediate_size, dropout) for _ in range(num_layers)])
        self.bg_token = nn.Parameter(torch.empty(1, 1, hidden_size))
        nn.init.normal_(self.bg_token, mean=0., std=.02)
        self.head_dim = intermediate_size

        def head():
            return nn.Sequential(nn.Linear(hidden_size, self.head_dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(self.head_dim, self.head_dim))

        self.res_out_norm = nn.LayerNorm(hidden_size)
        self.res_head = head()
        self.res_feat_norm = nn.LayerNorm(self.head_dim)
        self.prompt_out_norm = nn.LayerNorm(hidden_size)
        self.prompt_head = head()
        self.prompt_feat_norm = nn.LayerNorm(self.head_dim)
        self.mask_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x, prompt, valid):
        if x.size(1) == 0:
            return x.new_empty(x.size(0), 0)
        # Give all-padding rows a single zero input key in both residue attention paths.
        keys = valid.clone()
        keys[:, 0] |= ~valid.any(1)
        for layer in self.layers:
            x, prompt = layer(x, prompt, valid, keys, self.bg_token)
        res_feat = self.res_feat_norm(self.res_head(self.res_out_norm(x)))
        prompt_feat = self.prompt_feat_norm(self.prompt_head(self.prompt_out_norm(prompt.mean(dim=1))))
        logits = (res_feat.float() * prompt_feat.float()[:, None, :]).sum(-1) / math.sqrt(self.head_dim)
        return (logits + self.mask_bias.float()).masked_fill(~valid, -1e4)


class ProteinSAMV2(nn.Module):
    decode_masks_to_spans = staticmethod(decode_masks_to_spans)

    def __init__(self, esm_dim=2560, prompt_dim=4096, num_heads=8, num_layers=2,
                 intermediate_size=1280, dropout=.1):
        super().__init__()
        self.init_args = dict(esm_dim=esm_dim, prompt_dim=prompt_dim, num_heads=num_heads,
                              num_layers=num_layers, intermediate_size=intermediate_size, dropout=dropout)
        self.prompt_proj = nn.Sequential(nn.Linear(prompt_dim, esm_dim), nn.LayerNorm(esm_dim))
        self.esm_norm = nn.LayerNorm(esm_dim)
        self.pos_scale = nn.Parameter(torch.tensor(0.5))
        self.decoder = PositionDecoderV2(esm_dim, num_heads, num_layers, intermediate_size, dropout)

    def forward(self, external_esm_embeddings, residue_attention_mask, external_prompt_embeddings,
                residue_labels=None, sample_weights=None, point_positions=None):
        x = external_esm_embeddings
        valid = residue_attention_mask.bool()
        if x.ndim != 3 or valid.shape != x.shape[:2]:
            raise ValueError("expected residues [B,L,D] and matching [B,L] mask")
        prompt = external_prompt_embeddings
        if prompt.ndim == 2:
            prompt = prompt[:, None]
        if prompt.ndim != 3 or prompt.shape[0] != len(x) or not prompt.size(1):
            raise ValueError("expected at least one prompt per protein")
        dtype = self.prompt_proj[0].weight.dtype
        x_clean = x.to(dtype).masked_fill(~valid[..., None], 0)
        pos = sinusoidal(x.size(1), x.size(2), x.device, dtype)
        pos_scaled = pos * self.pos_scale.to(dtype)
        x_in = (self.esm_norm(x_clean) + pos_scaled).masked_fill(~valid[..., None], 0)
        prompt = self.prompt_proj(prompt.to(dtype))
        if point_positions is not None:
            if (not torch.is_tensor(point_positions) or point_positions.shape != (len(x),)
                    or point_positions.is_complex() or point_positions.dtype == torch.bool):
                raise ValueError("expected numeric point_positions [B]")
            if x.size(1):
                pp = point_positions.to(device=x.device)
                has_point = pp >= 0
                valid_len = valid.sum(1).clamp_min(1)
                idx = pp.masked_fill(~has_point, 0).minimum(valid_len - 1).long()
                pos_hint = pos_scaled[idx]
                prompt = torch.where(has_point[:, None, None], prompt + pos_hint[:, None, :], prompt)
        logits = self.decoder(x_in, prompt, valid)
        probs = logits.float().sigmoid().masked_fill(~valid, 0)
        out = dict(mask_logits=logits, mask_probs=probs, mask_predictions=(probs >= .5) & valid)
        if residue_labels is not None:
            out.update(mask_losses(logits, residue_labels, valid, sample_weights))
        return out

    def save_model(self, path):
        torch.save(dict(init_args=self.init_args, model_state_dict=self.state_dict()), path)

    @classmethod
    def load_model(cls, path, map_location="cpu"):
        snapshot = torch.load(path, map_location=map_location, weights_only=True)
        module = cls(**snapshot["init_args"])
        module.load_state_dict(snapshot["model_state_dict"], strict=True, assign=True)
        return module
