"""Flat bfloat16 records. Offsets are bytes, lengths and slices are residues."""
import json
import os
from pathlib import Path
import warnings

import torch


def _publish(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    with tmp.open("w") as f:
        json.dump(obj, f, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class ESMFeatureStoreWriter:
    """One writer per rank. Rank r owns shard r + n * num_shards.

    Only flushed records are visible after interruption. Unindexed tails are
    harmless. Once all rank indices are complete the last rank publishes the
    joint index atomically. Keep the same rank count when resuming.
    """
    def __init__(self, store_dir, hidden_size=2560, window_size=1536,
                 esm_model="esm2_t36_3B_UR50D", max_shard_bytes=4 << 30,
                 shard_rank=0, num_shards=1, flush_every=512):
        if not 0 <= shard_rank < num_shards or hidden_size < 1 or window_size < 1:
            raise ValueError("invalid rank, width or window")
        self.root = Path(store_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / ("index.json" if num_shards == 1 else f"rank_{shard_rank}.json")
        meta = dict(version=1, esm_model=esm_model, hidden_size=hidden_size,
                    dtype="bfloat16", window_size=window_size, stride=window_size // 2,
                    num_shards=num_shards)
        self.index = dict(meta, records={})
        for path in dict.fromkeys((self.root / "index.json", self.path)):
            if path.exists():
                old = json.loads(path.read_bytes())
                if any(old.get(k) != v for k, v in meta.items()):
                    raise ValueError(f"incompatible store: {path}")
                if path == self.path:
                    self.index = old
        self.records = self.index["records"]
        self.shard = max((v["shard"] for v in self.records.values()), default=shard_rank)
        self.num_shards = num_shards
        self.limit, self.flush_every = max_shard_bytes, flush_every
        self.file = None
        self.pending = 0
        # Only one stat per shard on resume, including for large prompt stores.
        ends = {}
        for r in self.records.values():
            end = r["offset"] + r["length"] * hidden_size * 2
            ends[r["shard"]] = max(end, ends.get(r["shard"], 0))
        for shard, end in ends.items():
            path = self.root / f"shard_{shard:03d}.bin"
            if path.stat().st_size < end:
                raise IOError(f"truncated shard {path}")

    def write(self, uid, features):
        if uid in self.records:
            raise KeyError(uid)
        if features.ndim != 2 or features.size(1) != self.index["hidden_size"] or not len(features):
            raise ValueError(f"invalid shape {features.shape}")
        x = features.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        while True:
            if self.file is None:
                self.file = (self.root / f"shard_{self.shard:03d}.bin").open("ab")
            offset = self.file.tell()
            if offset == 0 or offset + x.numel() * 2 <= self.limit:
                break
            self.flush()
            self.file.close()
            self.file = None
            self.shard += self.num_shards
        self.file.write(memoryview(x.view(torch.uint8).numpy()))
        self.records[uid] = dict(shard=self.shard, offset=offset, length=len(x))
        self.pending += 1
        if self.pending >= self.flush_every:
            self.flush()

    add = write

    def flush(self, complete=False):
        if self.file:
            self.file.flush()
            os.fsync(self.file.fileno())
        self.index["complete"] = complete
        _publish(self.path, self.index)
        self.pending = 0

    def close(self, complete=True):
        self.flush(complete)
        if self.file:
            self.file.close()
            self.file = None
        if complete and self.num_shards > 1:
            joint = dict(self.index, records={})
            for rank in range(self.num_shards):
                path = self.root / f"rank_{rank}.json"
                if not path.exists():
                    return
                part = json.loads(path.read_bytes())
                if not part["complete"]:
                    return
                if {**part, "records": None} != {**joint, "records": None}:
                    raise ValueError("rank metadata mismatch")
                if joint["records"].keys() & part["records"].keys():
                    raise ValueError("duplicate uid between ranks")
                joint["records"].update(part["records"])
            _publish(self.root / "index.json", joint)

    def __enter__(self):
        return self

    def __exit__(self, kind, *args):
        self.close(kind is None)


class ESMFeatureStore:
    def __init__(self, store_dir):
        self.root = Path(store_dir)
        self.index = json.loads((self.root / "index.json").read_bytes())
        if self.index["version"] != 1 or self.index["dtype"] != "bfloat16":
            raise ValueError("unsupported feature format")
        self.hidden_size = self.index["hidden_size"]
        self.records = self.index["records"]
        self._pid, self._fds = os.getpid(), {}

    def __getstate__(self):
        return dict(vars(self), _fds={})

    def __contains__(self, uid):
        return uid in self.records

    def get(self, uid, start=0, end=None):
        """View on the pread buffer, without a second copy. Treat as read-only."""
        r = self.records[uid]
        end = r["length"] if end is None else end
        if not 0 <= start <= end <= r["length"]:
            raise IndexError((uid, start, end))
        if start == end:
            return torch.empty(0, self.hidden_size, dtype=torch.bfloat16)
        if os.getpid() != self._pid:
            self.close()
            self._pid = os.getpid()
        k = r["shard"]
        if k not in self._fds:
            self._fds[k] = os.open(self.root / f"shard_{k:03d}.bin", os.O_RDONLY)
        row = 2 * self.hidden_size
        size = (end - start) * row
        buf = os.pread(self._fds[k], size, r["offset"] + start * row)
        if len(buf) != size:
            raise IOError(f"short read: {uid}")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The given buffer is not writable")
            return torch.frombuffer(buf, dtype=torch.bfloat16).view(-1, self.hidden_size)

    def close(self):
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def __del__(self):
        if hasattr(self, "_fds"):
            self.close()
