from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from model_grounding_segformer.protein_sam_v2 import QKAttention

FRAGMENT_ADAPTER_ARCHS = ("default", "prenorm_qknorm")
PRENORM_OUT_NORM_INIT = 0.0135


class FeedForwardNetwork(nn.Module):
    def __init__(self, emb_dim: int, dropout: float, ff_expansion: float = 2.0) -> None:
        super().__init__()
        self.ffn = nn.Sequential(
            nn.LayerNorm(emb_dim),
            nn.Linear(emb_dim, int(ff_expansion * emb_dim)),
            nn.GELU(),
            nn.Linear(int(ff_expansion * emb_dim), emb_dim),
            nn.Dropout(dropout),
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.ffn(hidden_states)


class AttentionLayer(nn.Module):
    def __init__(self, emb_dim: int, num_heads: int, dropout: float, ff_expansion: int = 2) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(emb_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = FeedForwardNetwork(emb_dim, dropout, ff_expansion=ff_expansion)
        self.output_layer_norm = nn.LayerNorm(emb_dim)

    def forward(self, hidden_states: Tensor) -> Tensor:
        residuals = hidden_states
        hidden_states = hidden_states.unsqueeze(0)
        attended, _ = self.attn(hidden_states, hidden_states, hidden_states)
        attended = attended.squeeze(0)
        hidden_states = self.ffn(residuals + attended) + residuals
        return self.output_layer_norm(hidden_states)


class CrossAttentionLayer(nn.Module):
    def __init__(self, emb_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(emb_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = FeedForwardNetwork(emb_dim, dropout, ff_expansion=0.5)
        self.output_layer_norm = nn.LayerNorm(emb_dim)

    def forward(self, latents: Tensor, memory: Tensor) -> Tensor:
        residuals = latents
        latents_b = latents.unsqueeze(0)
        memory_b = memory.unsqueeze(0)
        attended, _ = self.attn(latents_b, memory_b, memory_b, need_weights=False)
        attended = attended.squeeze(0)
        latents = self.ffn(residuals + attended) + residuals
        return self.output_layer_norm(latents)


class PreNormCrossAttentionLayer(nn.Module):
    def __init__(self, emb_dim: int, num_heads: int, dropout: float, ff_expansion: float = 1.0) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(emb_dim)
        self.norm_kv = nn.LayerNorm(emb_dim)
        self.attn = QKAttention(emb_dim, num_heads, dropout)
        self.drop = nn.Dropout(dropout)
        self.ffn = FeedForwardNetwork(emb_dim, dropout, ff_expansion=ff_expansion)

    def forward(self, latents: Tensor, memory: Tensor) -> Tensor:
        q = self.norm_q(latents).unsqueeze(0)
        kv = self.norm_kv(memory).unsqueeze(0)
        latents = latents + self.drop(self.attn(q, kv, kv).squeeze(0))
        return latents + self.ffn(latents)


class PreNormAttentionLayer(nn.Module):
    def __init__(self, emb_dim: int, num_heads: int, dropout: float, ff_expansion: float = 1.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(emb_dim)
        self.attn = QKAttention(emb_dim, num_heads, dropout)
        self.drop = nn.Dropout(dropout)
        self.ffn = FeedForwardNetwork(emb_dim, dropout, ff_expansion=ff_expansion)

    def forward(self, hidden_states: Tensor) -> Tensor:
        h = self.norm(hidden_states).unsqueeze(0)
        hidden_states = hidden_states + self.drop(self.attn(h, h, h).squeeze(0))
        return hidden_states + self.ffn(hidden_states)


def normalize_spans(ref, length, device):
    """Canonical union in residue coordinates. A missing interval falls back to one residue."""
    if not length:
        raise ValueError("empty protein")
    if torch.is_tensor(ref) and ref.dtype == torch.bool:
        if ref.shape != (length,):
            raise ValueError("expected bool [L]")
        mask = ref.to(device).clone()
        fallback = 0
    else:
        ref = torch.as_tensor(ref, dtype=torch.long).reshape(-1, 2).tolist()
        fallback = min(length - 1, max(0, ref[0][0])) if ref else 0
        mask = torch.zeros(length, dtype=torch.bool, device=device)
        for a, b in ref:
            if max(a, 0) < min(b, length):
                mask[max(a, 0):min(b, length)] = True
    edges = torch.diff(nn.functional.pad(mask.int(), (1, 1))).nonzero().flatten().tolist()
    if not edges:
        mask[fallback] = True
        edges = [fallback, fallback + 1]
    return list(zip(edges[::2], edges[1::2])), mask, mask.nonzero().flatten()


class RelativePositionEncoder(nn.Module):
    def __init__(self, emb_dim, max_distance_bucket=10, ratio_buckets=8):
        super().__init__()
        self.distance_thresholds = (1, 2, 3, 4, 8, 16, 32, 64, 128)
        self.length_thresholds = (1, 4, 8, 16, 32, 64, 128, 256, 512)
        self.max_distance_bucket = max_distance_bucket
        self.ratio_buckets = ratio_buckets
        for name in ("rel_start", "rel_end", "distance", "length", "fg_size", "span_width", "gap"):
            setattr(self, name + "_emb", nn.Embedding(max_distance_bucket, emb_dim))
        self.num_segs_emb = nn.Embedding(4, emb_dim)
        self.ratio_emb = nn.Embedding(ratio_buckets, emb_dim)
        self.abs_ratio_emb = nn.Embedding(ratio_buckets, emb_dim)
        self.direction_emb = nn.Embedding(3, emb_dim)
        self.overlap_emb = nn.Embedding(3, emb_dim)
        self.type_emb = nn.Embedding(3, emb_dim)
        self.position_score_bias = nn.Embedding(max_distance_bucket, 1)
        self.direction_score_bias = nn.Embedding(3, 1)
        # Start with content-only scores. Unit-variance scalar biases would
        # dominate the small cosine similarities of random high-dimensional keys.
        nn.init.zeros_(self.position_score_bias.weight)
        nn.init.zeros_(self.direction_score_bias.weight)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Historical adapters encode overlap as a binary flag. Even strict=False
        # rejects size mismatches, so migrate that table before recursive loading.
        key = prefix + "overlap_emb.weight"
        old = state_dict.get(key)
        if old is not None and old.shape[0] == 2:
            state_dict[key] = old[[0, 1, 1]]
            for name in ("fg_size_emb", "span_width_emb", "gap_emb", "num_segs_emb", "abs_ratio_emb"):
                weight = getattr(self, name).weight
                state_dict.setdefault(prefix + name + ".weight", old.new_zeros(weight.shape))
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _bucket(self, values, length=False):
        thresholds = self.length_thresholds if length else self.distance_thresholds
        return torch.bucketize(values, values.new_tensor(thresholds), right=True).clamp_max(
            self.max_distance_bucket - 1)

    def _ratio(self, offset, width):
        return (offset * self.ratio_buckets // max(width - 1, 1)).clamp(0, self.ratio_buckets - 1)

    def local(self, pos, spans, length):
        seg = pos.new_tensor(spans)
        idx = torch.searchsorted(seg[:, 1].contiguous(), pos, right=True)
        start, end = spans[0][0], spans[-1][1]
        n = len(spans)
        group = 0 if n == 1 else 1 if n == 2 else 2 if n <= 4 else 3
        return (self.rel_start_emb(self._bucket(pos - seg[idx, 0]))
                + self.rel_end_emb(self._bucket(seg[idx, 1] - 1 - pos))
                + self.ratio_emb(self._ratio(pos - start, end - start))
                + self.abs_ratio_emb(self._ratio(pos, length))
                + self.fg_size_emb(self._bucket(pos.new_tensor(len(pos)), True))
                + self.num_segs_emb.weight[group]
                + self.span_width_emb(self._bucket(pos.new_tensor(end - start), True))
                + self.type_emb.weight[0])

    def sub_fragment(self, a, b, spans):
        start, end = spans[0][0], spans[-1][1]
        s, e = a.new_tensor(spans).T
        # Gap to the nearest segment outside the segment(s) represented by the block.
        left = torch.searchsorted(e.contiguous(), a, right=True)
        right = torch.searchsorted(s.contiguous(), b)
        gap = torch.minimum(
            torch.where(left > 0, s[left] - e[left - 1], 10000),
            torch.where(right < len(s), s[right.clamp_max(len(s) - 1)] - e[right - 1], 10000))
        return (self.ratio_emb(self._ratio((a + b - 1) // 2 - start, end - start))
                + self.length_emb(self._bucket(b - a, True))
                + self.gap_emb(self._bucket(gap)) + self.type_emb.weight[1])

    def global_context(self, a, b, positions, overlap, length):
        center = (a + b - 1) // 2
        distance = self._bucket((center[:, None] - positions).abs().amin(-1))
        direction = (center >= positions[0]).long() + (center > positions[-1]).long()
        kind = (overlap > 0).long() + (overlap >= .8).long()
        context = (self.distance_emb(distance) + self.direction_emb(direction)
                   + self.overlap_emb(kind) + self.abs_ratio_emb(self._ratio(center, length))
                   + self.type_emb.weight[2])
        bias = self.position_score_bias(distance) + self.direction_score_bias(direction)
        return context, bias.flatten()


class BlockCompressor(nn.Module):
    def __init__(self, emb_dim: int, block_size: int, max_tokens: Optional[int] = None) -> None:
        super().__init__()
        self.block_size = max(block_size, 1)
        self.max_tokens = max_tokens
        self.score = nn.Linear(emb_dim, 1)
        self.out_norm = nn.LayerNorm(emb_dim)

    def forward(self, tokens: Tensor, positions: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        seq_len = tokens.size(0)
        if seq_len == 0:
            raise ValueError("BlockCompressor received an empty token sequence")

        block_size = self.block_size
        if self.max_tokens is not None and self.max_tokens > 0:
            block_size = max(block_size, (seq_len + self.max_tokens - 1) // self.max_tokens)

        compressed = []
        block_starts = []
        block_ends = []
        for left in range(0, seq_len, block_size):
            right = min(left + block_size, seq_len)
            block = tokens[left:right]
            weights = torch.softmax(self.score(block).squeeze(-1), dim=0)
            compressed.append((weights.unsqueeze(-1) * block).sum(dim=0))
            block_starts.append(positions[left])
            block_ends.append(positions[right - 1] + 1)

        return (
            self.out_norm(torch.stack(compressed, dim=0)),
            torch.stack(block_starts, dim=0),
            torch.stack(block_ends, dim=0),
        )


class SpanAwareBlockCompressor(BlockCompressor):
    def forward(self, tokens, positions, spans=None):
        if spans is None:
            breaks = (positions.diff() != 1).nonzero().flatten().tolist()
            boundaries = [0] + [i + 1 for i in breaks] + [len(tokens)]
            spans = [(int(positions[i]), int(positions[j - 1]) + 1)
                     for i, j in zip(boundaries, boundaries[1:])]
        if len(spans) == 1:
            return super().forward(tokens, positions)
        budget = min(self.max_tokens or len(tokens), len(tokens))
        sizes = [b - a for a, b in spans]
        if len(spans) > budget:
            # Removing the smallest gaps is equivalent to repeated nearest-neighbour merges.
            gaps = sorted(range(len(spans) - 1), key=lambda i: spans[i+1][0] - spans[i][1])
            merge = set(gaps[:len(spans) - budget])
            groups = [sizes[0]]
            for i, size in enumerate(sizes[1:]):
                if i in merge:
                    groups[-1] += size
                else:
                    groups.append(size)
        else:
            counts = [1] * len(sizes)
            for _ in range(budget - len(sizes)):
                j = max((i for i in range(len(sizes)) if counts[i] < sizes[i]),
                        key=lambda i: sizes[i] / counts[i])
                counts[j] += 1
            groups = [n // c + int(i < n % c) for n, c in zip(sizes, counts) for i in range(c)]
        chunks = tokens.split(groups)
        coords = positions.split(groups)
        pooled = [(self.score(t).softmax(0) * t).sum(0) for t in chunks]
        return (self.out_norm(torch.stack(pooled)), torch.stack([p[0] for p in coords]),
                torch.stack([p[-1] + 1 for p in coords]))


class GlobalTopKSelector(nn.Module):
    def __init__(self, emb_dim, topk):
        super().__init__()
        self.topk = topk
        self.query_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.key_proj = nn.Linear(emb_dim, emb_dim, bias=False)

    @staticmethod
    def background(x, mask, compressor):
        size = compressor.block_size
        pad = (-len(x)) % size
        blocks = nn.functional.pad(x, (0, 0, 0, pad)).reshape(-1, size, x.size(1))
        a = torch.arange(0, len(x), size, device=x.device)
        b = (a + size).clamp_max(len(x))
        ratio = nn.functional.pad(mask, (0, pad)).reshape(-1, size).sum(1) / (b - a)
        invalid = nn.functional.pad(mask, (0, pad), value=True).reshape(-1, size)
        scores = compressor.score(blocks).squeeze(-1).masked_fill(invalid, -torch.inf)
        # Avoid all -inf softmax even in blocks later excluded by top-k.
        scores = scores.masked_fill(invalid.all(1, keepdim=True), 0)
        weights = scores.softmax(1).masked_fill(invalid, 0)
        return compressor.out_norm((weights[..., None] * blocks).sum(1)), a, b, ratio

    def forward(self, summary, tokens, overlap, bias):
        eligible = (overlap < .8).nonzero().flatten()
        # AdamW can align many key/query coordinates in a single update.
        # Bound the content term in [-1, 1] and keep reductions in fp32 even
        # under bf16 autocast. Reuse the same scores for ranking and gating.
        query = self.query_proj(summary).float()
        keys = self.key_proj(tokens).float()
        scores = nn.functional.cosine_similarity(keys, query, dim=-1) + bias.float()
        k = min(max(0, self.topk), len(eligible))
        idx = eligible[scores[eligible].topk(k).indices].sort().values
        gate = 1 + .2 * scores[idx].tanh()
        return tokens[idx] * gate[:, None].to(tokens.dtype)


class HierarchicalFragmentAdapter(nn.Module):
    def __init__(
        self,
        protein_emb_dim: int,
        text_emb_dim: int,
        latent_size: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
        fragment_block_size: int = 4,
        global_block_size: int = 32,
        global_topk: int = 8,
        max_sub_tokens: int = 8,
        arch: str = "default",
    ) -> None:
        super().__init__()
        if arch not in FRAGMENT_ADAPTER_ARCHS:
            raise ValueError(f"Invalid fragment_adapter_arch: {arch!r}")
        self.latents = nn.Parameter(torch.randn(latent_size, protein_emb_dim))
        self.latent_layer_norm = nn.LayerNorm(protein_emb_dim)
        self.position_encoder = RelativePositionEncoder(protein_emb_dim)
        self.fragment_compressor = SpanAwareBlockCompressor(
            protein_emb_dim, block_size=fragment_block_size, max_tokens=max_sub_tokens
        )
        self.global_compressor = BlockCompressor(
            protein_emb_dim, block_size=global_block_size, max_tokens=None
        )
        self.global_selector = GlobalTopKSelector(protein_emb_dim, topk=global_topk)
        if arch == "default":
            self.cross_attention = CrossAttentionLayer(protein_emb_dim, num_heads, dropout)
            self.self_attention_layers = nn.ModuleList(
                [AttentionLayer(protein_emb_dim, num_heads, dropout, ff_expansion=1) for _ in range(num_layers - 1)]
            )
        else:
            self.cross_attention = PreNormCrossAttentionLayer(protein_emb_dim, num_heads, dropout, ff_expansion=1.0)
            self.self_attention_layers = nn.ModuleList(
                [PreNormAttentionLayer(protein_emb_dim, num_heads, dropout, ff_expansion=1.0)
                 for _ in range(num_layers - 1)]
            )
        self.output_proj = nn.Linear(protein_emb_dim, text_emb_dim, bias=False)
        self.out_layer_norm = nn.LayerNorm(text_emb_dim)
        if arch == "prenorm_qknorm":
            nn.init.constant_(self.out_layer_norm.weight, PRENORM_OUT_NORM_INIT)
            nn.init.zeros_(self.out_layer_norm.bias)

    def forward(self, protein_features: Tensor,
                position_ref: Tuple[int, int] | Sequence[Tuple[int, int]] | Tensor) -> Tensor:
        length = len(protein_features)
        spans, mask, pos = normalize_spans(position_ref, length, protein_features.device)
        raw = protein_features[pos]
        local = raw + self.position_encoder.local(pos, spans, length)
        sub, a, b = self.fragment_compressor(raw, pos, spans)
        sub = sub + self.position_encoder.sub_fragment(a, b, spans)
        bg, a, b, overlap = self.global_selector.background(protein_features, mask, self.global_compressor)
        context, bias = self.position_encoder.global_context(a, b, pos, overlap, length)
        selected = self.global_selector(sub.mean(0), bg + context, overlap, bias)
        memory = torch.cat((local, sub, selected))
        latents = self.cross_attention(self.latent_layer_norm(self.latents), memory)
        for layer in self.self_attention_layers:
            latents = layer(latents)
        return self.out_layer_norm(self.output_proj(latents))
