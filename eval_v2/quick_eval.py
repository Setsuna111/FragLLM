"""Offline quick evaluation of v2 predictions.

    python eval_v2/quick_eval.py --pred-dir predictions --splits val --skip-bertscore

metrics[task][split][stratum] uses sample means for residue/union scores,
pooled counts for instance metrics, and one vote per matched text pair.
A missing stratum is omitted. Unsupported means are null. An empty prediction
on an evaluated row scores zero for positive retrieval. Input order is immaterial.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import html
from itertools import islice
import json
import os
from pathlib import Path
import re
import unicodedata

from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("referring", "grounding", "discovery")
SPLITS = ("test", "temporal_new", "val")
MODEL = "biobert-large-cased-v1.1"


def rouge_l(pred, ref):
    x, y = (re.findall(r"[a-z0-9]+", s.lower()) for s in (pred, ref))
    if not x or not y:
        return 0.0
    if x == y:
        return 1.0
    dp = [0] * (len(y) + 1)
    for word in x:
        prev = 0
        for j, other in enumerate(y, 1):
            old = dp[j]
            dp[j] = prev + 1 if word == other else max(old, dp[j - 1])
            prev = old
    return 2 * dp[-1] / (len(x) + len(y))


def model_path(explicit=None):
    env = os.getenv("FRAGLLM_BIOBERT_PATH")
    candidates = [Path(explicit)] if explicit else [
        *([Path(env)] if env else []), ROOT / "cache" / MODEL,
        Path("/project/fileset/02012503/240307004/cache/hf") / MODEL,
        ROOT.parent / "pretrained_model" / MODEL,
    ]
    for path in candidates:
        if (path / "config.json").is_file() and any(
            (path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
        ):
            return path
    raise FileNotFoundError(f"Missing local BioBERT at {candidates}. Use --skip-bertscore to skip.")


class BioBERTScorer:
    def __init__(self, path=None, num_layers=24, batch_size=64, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer, BertConfig

        path = model_path(path)
        # The original cased BioBERT config omits model_type.
        cfg = BertConfig.from_pretrained(path, local_files_only=True)
        if not 0 <= num_layers <= cfg.num_hidden_layers:
            raise ValueError(f"Hidden layer {num_layers} outside 0..{cfg.num_hidden_layers}")
        self.layer, self.batch_size = num_layers, batch_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = torch.float32
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, config=cfg, do_lower_case=False, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            path, config=cfg, dtype=dtype, local_files_only=True).to(self.device).eval()
        self.special = torch.tensor(self.tokenizer.all_special_ids, device=self.device)

    def score(self, pairs):
        """Score pairs in length buckets, retaining at most 8192 padded tokens per forward."""
        import torch

        scores = [0.0] * len(pairs)
        order = sorted((i for i, (p, r) in enumerate(pairs) if p.strip() and r.strip()),
                       key=lambda i: max(map(len, pairs[i])))
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                ids = order[start:start + self.batch_size]
                texts = [s for i in ids for s in pairs[i]]
                tokens = self.tokenizer(texts, truncation=True, max_length=512,
                                        padding=True, return_tensors="pt")
                step = max(1, 4096 // tokens.input_ids.size(1))
                for k in range(0, len(ids), step):
                    batch = {key: v[2*k:2*(k + step)].to(self.device) for key, v in tokens.items()}
                    values = self._batch(batch, [pairs[i] for i in ids[k:k + step]])
                    for i, val in zip(ids[k:k + step], values):
                        scores[i] = val
        return scores

    def _batch(self, batch, pairs):
        import torch

        valid = batch["attention_mask"].bool() & ~torch.isin(batch["input_ids"], self.special)
        p_mask, r_mask = valid[::2], valid[1::2]
        hidden = self.model(**batch, output_hidden_states=True).hidden_states[self.layer]
        vectors = torch.nn.functional.normalize(hidden.float(), dim=-1)
        sim = torch.bmm(vectors[::2], vectors[1::2].transpose(1, 2))
        sim.masked_fill_(~(p_mask.unsqueeze(2) & r_mask.unsqueeze(1)), -1.0)
        p = sim.amax(2).masked_fill(~p_mask, 0).sum(1) / p_mask.sum(1).clamp_min(1)
        r = sim.amax(1).masked_fill(~r_mask, 0).sum(1) / r_mask.sum(1).clamp_min(1)
        present = p_mask.any(1) & r_mask.any(1)
        identical = torch.tensor([a == b for a, b in pairs], device=self.device)
        denom = p + r
        f1 = (2 * p * r / denom.masked_fill(denom == 0, 1)).masked_fill(denom == 0, 0)
        return torch.where(present, torch.where(identical, 1.0, f1), 0.0).tolist()


# Surface forms and common ChEBI identifiers, without requiring an ontology.
_LIGANDS = (
    ("29105", "zn", "zn2", "zinc"),
    ("18420", "mg", "mg2", "magnesium"),
    ("29108", "ca", "ca2", "calcium"),
    ("24875 29033 29034", "fe", "fe2", "fe3", "iron", "fe cation", "ferrous", "ferric"),
    ("29035", "mn", "mn2", "manganese"),
    ("23378 29036 49552", "cu", "cu2", "cu cation", "copper"),
    ("29101", "na", "sodium"),
    ("29103", "k", "potassium"),
    ("57540", "nad", "nicotinamide adenine dinucleotide"),
    ("58349", "nadp", "nicotinamide adenine dinucleotide phosphate"),
    ("30616", "atp", "adenosine triphosphate", "adenosine 5 triphosphate"),
    ("37565", "gtp", "guanosine triphosphate", "guanosine 5 triphosphate"),
    ("58189", "gdp", "guanosine diphosphate", "guanosine 5 diphosphate"),
    ("37563", "ctp", "cytidine triphosphate", "cytidine 5 triphosphate"),
    ("46398", "utp", "uridine triphosphate", "uridine 5 triphosphate"),
    ("456216", "adp", "adenosine diphosphate", "adenosine 5 diphosphate"),
    ("456215", "amp", "adenosine monophosphate", "adenosine 5 monophosphate"),
    ("57692", "fad", "flavin adenine dinucleotide"),
    ("58210", "fmn", "flavin mononucleotide"),
    ("30413", "heme", "haem"),
    ("60344", "heme b", "haem b"),
    ("61717", "heme c", "haem c"),
    ("59789", "sam", "s adenosyl l methionine", "s adenosylmethionine", "adomet"),
    ("597326", "plp", "pyridoxal 5 phosphate", "pyridoxal phosphate"),
    ("57287", "coa", "coenzyme a"),
    ("", "fe s", "iron sulfur", "iron sulphur"),
    ("49883", "4fe 4s cluster", "4fe 4s"),
    ("190135", "2fe 2s cluster", "2fe 2s"),
)


def _words(text):
    return re.findall(r"[a-z]+|[0-9]+", text.lower())


_ALIASES = {}
for _ids, *_names in _LIGANDS:
    for _key in _names + ["chebi " + i for i in _ids.split()]:
        _ALIASES["".join(_words(_key))] = _names


@lru_cache(maxsize=4096)
def _ligand_pattern(name, ligand_id):
    forms = set()
    for term in (name, ligand_id):
        words = _words(term)
        if words:
            forms.add(" ".join(words))
            forms.update(_ALIASES.get("".join(words), ()))
    if not forms:
        return None
    variants = [r"[\s()'’+,:\[\]>‐‑–-]*".join(_words(s)) for s in sorted(forms, key=len, reverse=True)]
    return re.compile(r"\b(?:" + "|".join(variants) + r")\b")


# Keep chemical locants (5,6,7,8-) and lists under one negation in the same clause.
_CLAUSE = re.compile(r"[;.!?]|\b(?:but|however|whereas|yet|although)\b|"
                     r",\s+(?=(?:it\s+)?(?:binds?|coordinates?|recognizes?|interacts?|requires?|has|uses?)\b)")
_NEG = re.compile(r"\b(?:not|no|never|neither|nor|lacks?|lacking|lacked|unable|cannot|"
                  r"without|absent|absence|lost|loss|fails?|failed|non[- ‐‑–]?binding)\b|n['’]t\b")
_NEG_AFTER = re.compile(r"^[\s()+‐‑–-]*(?:binding\s+(?:activity\s+)?)?(?:(?:is|was|are|were|has been)\s+)?"
                        r"(?:absent|lost|lacking|abolished|undetectable|not|never|cannot|"
                        r"does\s+not\s+bind|non[- ‐‑–]?binding)\b")


def ligand_match(text, name, ligand_id=""):
    pattern = _ligand_pattern(unicodedata.normalize("NFKC", name or ""), ligand_id or "")
    if not pattern:
        return False
    for clause in _CLAUSE.split(unicodedata.normalize("NFKC", text).lower()):
        for hit in pattern.finditer(clause):
            before = " ".join(clause[:hit.start()].split()[-10:])
            if not _NEG.search(before) and not _NEG_AFTER.match(clause[hit.end():]):
                return True
    return False


def residues(inst, length):
    sites = set()
    for start, end in inst["spans"]:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= length:
            raise ValueError(f"Invalid half-open span [{start}, {end}) for length {length}")
        sites.update(range(start, end))
    return sites


def iou(a, b):
    n = len(a & b)
    return n / (len(a) + len(b) - n) if n else 0.0


def match_instances(pred, gold):
    """Maximize total residue IoU first, then accept assignments at IoU >= 0.5."""
    if not pred or not gold:
        return {}
    matrix = [[iou(p, g) for g in gold] for p in pred]
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    return {int(i): int(j) for i, j in zip(rows, cols) if matrix[i][j] >= 0.5}


def grounding(row, pred, abstain):
    gold = [residues(inst, row["length"]) for inst in row["target_instances"]]
    p, g = set().union(*pred), set().union(*gold)
    reject = abstain or not p
    if not row["is_positive"]:
        counts = dict(neg_n=1, correct_reject=int(reject), e2e_f1=int(reject), e2e_iou=int(reject))
        kind = {"hard_same_family": "hard", "easy_cross_family": "easy"}.get(row["negative_type"])
        if kind:
            counts.update({kind + "_n": 1, kind + "_fp": int(not reject)})
        return counts

    if reject:
        pred, p = [], set()
    f1 = 2 * len(p & g) / (len(p) + len(g)) if g else 0.0
    overlap = iou(p, g)
    counts = dict(false_reject=int(reject), e2e_f1=f1, e2e_iou=overlap)
    slices = ["pos"]
    if 1 <= len(g) <= 5:
        slices.append("short_1_5")
    if row.get("has_discontinuous_target") or any(len(x["spans"]) > 1 for x in row["target_instances"]):
        slices.append("discontinuous")
    for key in slices:
        counts[key + "_n"] = 1
        counts[key + "_residue_f1"] = f1
        counts[key + "_residue_iou"] = overlap

    tp = len(match_instances(pred, gold))
    counts.update(tp=tp, instances=len(pred) + len(gold))
    if row.get("num_targets", len(gold)) > 1:
        counts.update(multi_target_n=1, multi_tp=tp, multi_instances=len(pred) + len(gold))
    return counts


def discovery(row, pred):
    gold = [residues(x, row["length"]) for x in row["target_instances"]]
    ignored = [residues(x, row["length"]) for x in row.get("ignore_instances", [])]
    matches = match_instances(pred, gold)
    exempt = {i for i, p in enumerate(pred) if i not in matches and any(iou(p, x) >= 0.5 for x in ignored)}
    tp = len(matches)
    raw_fp = len(pred) - tp
    counts = dict(tp_n=tp, raw_fp_n=raw_fp, exempt_fp_n=len(exempt), fp_n=raw_fp - len(exempt),
                  fn_n=len(gold) - tp, protein_union_iou=iou(set().union(*pred), set().union(*gold)))
    return counts, matches, exempt


def strata(row):
    yield "overall"
    if row.get("homology_tier"):
        yield row["homology_tier"]
    if (row.get("is_experimental_gold") or row.get("has_experimental_gold_target")
            or any(x.get("is_experimental_gold") for x in row.get("target_instances", []))):
        yield "experimental_gold"


def ratio(num, denom):
    return num / denom if denom else None


def summarize(task, c, skip):
    out = {"n": c["n"]}
    if task == "referring":
        out.update(non_empty_rate=c["non_empty"] / c["n"], rouge_l=c["rouge_l"] / c["n"],
                   biobert_f1=None if skip else c["bert"] / c["n"],
                   ligand_n=c["ligand_n"], ligand_acc=ratio(c["hit"], c["ligand_n"]))
    elif task == "grounding":
        for key in ("pos", "short_1_5", "discontinuous"):
            n = out[key + "_n"] = c[key + "_n"]
            for suffix in ("_residue_f1", "_residue_iou"):
                out[key + suffix] = ratio(c[key + suffix], n)
        neg, tp, fp = c["neg_n"], c["correct_reject"], c["false_reject"]
        hard = ratio(c["hard_fp"], c["hard_n"])
        out.update(neg_n=neg, hard_n=c["hard_n"], easy_n=c["easy_n"],
                   abstention_precision=tp / (tp + fp) if tp + fp else 0.0,
                   abstention_recall=ratio(tp, neg), abstention_f1=ratio(2 * tp, tp + fp + neg),
                   fpr_hard=hard, specificity_hard=1 - hard if hard is not None else None,
                   fpr_easy=ratio(c["easy_fp"], c["easy_n"]),
                   e2e_f1=c["e2e_f1"] / c["n"], e2e_iou=c["e2e_iou"] / c["n"],
                   instance_matched_f1_05=ratio(2 * c["tp"], c["instances"]),
                   multi_target_n=c["multi_target_n"],
                   multi_target_instance_matched_f1_05=ratio(2 * c["multi_tp"], c["multi_instances"]))
    else:
        for key in ("tp_n", "fp_n", "raw_fp_n", "exempt_fp_n", "fn_n"):
            out[key] = c[key]
        tp, fn = c["tp_n"], c["fn_n"]
        for prefix in ("", "raw_"):
            fp = c[prefix + "fp_n"]
            out[prefix + "loc_disc_precision"] = tp / (tp + fp) if tp + fp else 0.0
            out[prefix + "loc_disc_recall"] = ratio(tp, tp + fn)
            out[prefix + "loc_disc_f1"] = ratio(2 * tp, 2 * tp + fp + fn)
        out.update(protein_union_iou=c["protein_union_iou"] / c["n"], matched_pairs_n=tp,
                   matched_rouge_l=ratio(c["rouge_l"], tp),
                   matched_biobert_f1=None if skip else ratio(c["bert"], tp))
    return out


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def aligned(path, data_dir, task, split, limit):
    # Never silently credit missing predictions as correct abstentions.
    index = {}
    for pred in jsonl(path):
        sid = pred["sample_id"]
        if pred["task"] != task or sid in index:
            raise ValueError(f"Wrong task or duplicate prediction in {path}: {sid}")
        index[sid] = pred
    truth = data_dir / task / f"{split}.jsonl.gz"
    for row in islice(jsonl(truth), limit):
        sid = row["sample_id"]
        pred = index.pop(sid, None)
        if pred is None:
            raise ValueError(f"Missing prediction in {path}: {sid}")
        if (row["task"], row["split"], row["uid"]) != (task, split, pred["uid"]):
            raise ValueError(f"Task, split or UID mismatch: {sid}")
        yield row, pred
    if limit is None and index:
        raise ValueError(f"Unexpected prediction in {path}: {next(iter(index))}")


def evaluate(task, rows, scorer=None):
    totals = defaultdict(Counter)
    texts, text_groups, candidates = [], [], []
    for row, pred in rows:
        instances = pred["pred_instances"]
        groups = [totals[key] for key in strata(row)]
        pairs = []
        if task == "referring":
            text = instances[0]["text"].strip() if instances else ""
            name = (row.get("ligand_name") or "").strip()
            lid = (row.get("ligand_id") or "").strip()
            counts = dict(non_empty=int(bool(text)), ligand_n=int(bool(name or lid)),
                          hit=int(bool(name or lid) and ligand_match(text, name, lid)))
            pairs.append((text, row["referring_description"]))
            candidates.append((row, text))
        else:
            masks = [residues(x, row["length"]) for x in instances]
            if task == "grounding":
                counts = grounding(row, masks, bool(pred["pred_abstain"]))
            else:
                counts, matches, exempt = discovery(row, masks)
                candidates.append((row, instances, matches, exempt))
                pairs = [(instances[i]["text"], row["target_instances"][j]["referring_description"])
                         for i, j in matches.items()]
        counts["n"] = 1
        counts["rouge_l"] = sum(rouge_l(p, r) for p, r in pairs)
        for group in groups:
            group.update(counts)
        if scorer is not None:
            texts.extend(pairs)
            text_groups.extend([groups] * len(pairs))
    if not totals:
        raise ValueError(f"No {task} samples to evaluate")
    if texts:
        for value, groups in zip(scorer.score(texts), text_groups, strict=True):
            for group in groups:
                group["bert"] += value
    results = {key: summarize(task, c, scorer is None) for key, c in totals.items()}
    return results, select_samples(task, candidates)


# Avoid unrelated pseudo- words and reversible states such as GDP-bound inactive forms.
_INACTIVE = re.compile(r"\b(?:pseudo[- ]?(?:enzymes?|\w+ases?)|catalytically (?:inactive|dead|impaired)|"
                       r"inactive (?:enzyme|kinase|protease)|lacks? (?:\w+ ){0,4}(?:catalytic|enzymatic) activity|"
                       r"catalytic activity (?:\w+ ){0,4}lost)\b", re.I)


def select_samples(task, candidates):
    """Round-robin across overlapping strata in a stable, split-independent order."""
    if not candidates:
        return []
    limit = 20 if task == "referring" else 15
    pools = defaultdict(list)
    for item in sorted(candidates, key=lambda x: hashlib.sha256(x[0]["sample_id"].encode()).digest()):
        row = item[0]
        for key in strata(row):
            if key in ("low_le30", "experimental_gold"):
                pools[key].append(item)
        if task == "referring":
            if row.get("is_discontinuous") or len(row["spans"]) > 1:
                pools["discontinuous"].append(item)
            if _INACTIVE.search(row["referring_description"]):
                pools["inactive"].append(item)
        elif len(row["target_instances"]) > 1:
            pools["multiple"].append(item)
    selected = {}
    queues = [iter(pool) for pool in pools.values()]
    while queues and len(selected) < limit:
        for queue in queues.copy():
            item = next((x for x in queue if x[0]["sample_id"] not in selected), None)
            if item is None:
                queues.remove(queue)
            else:
                selected[item[0]["sample_id"]] = item
                if len(selected) == limit:
                    break
    for item in candidates:
        if len(selected) == limit:
            break
        selected[item[0]["sample_id"]] = item
    return list(selected.values())


def md(text):
    return html.escape(str(text), quote=False).replace("|", "&#124;").replace("\n", " ")


def samples_md(task, split, selected, names, model):
    lines = [f"# {md(model)} · {task} · {split}", "", "区间采用从 0 开始的半开区间 [start, end)。"]
    for row, *parts in selected:
        uid = row["uid"]
        gold = "是" if "experimental_gold" in strata(row) else "否"
        lines.extend(["", f"## {row['sample_id']} · {uid} · {md(names[split, uid])}", "",
                      f"{row['length']} aa · {row['homology_tier']} · "
                      f"max_fident_to_train={row.get('max_fident_to_train')} · 实验金标准={gold}", ""])
        if task == "referring":
            lines.extend([f"{md(row['ft_type'])} · `{row['spans']}`", "",
                          "| 真值描述 | 生成描述 |", "| --- | --- |",
                          f"| {md(row['referring_description'])} | {md(parts[0]) or '（空）'} |"])
        else:
            instances, matches, exempt = parts
            by_target = {j: i for i, j in matches.items()}

            def describe(i):
                x = instances[i]
                return f"P{i+1} `{x['spans']}` {md(x['text'])}"

            lines.extend(["| 真值实例 | 预测实例 | 匹配状态 |", "| --- | --- | --- |"])
            for j, target in enumerate(row["target_instances"]):
                left = f"T{j+1} `{target['spans']}` {md(target['referring_description'])}"
                if j in by_target:
                    lines.append(f"| {left} | {describe(by_target[j])} | TP |")
                else:
                    lines.append(f"| {left} | — | FN |")
            for i in range(len(instances)):
                if i not in matches:
                    status = "豁免 FP" if i in exempt else "FP"
                    lines.append(f"| — | {describe(i)} | {status} |")
    return "\n".join(lines) + "\n"


_COLUMNS = {
    "referring": {"n": "n", "非空率": "non_empty_rate", "BioBERT F1": "biobert_f1",
                  "ROUGE-L": "rouge_l", "配体准确率": "ligand_acc", "配体数": "ligand_n"},
    "grounding": {"n": "n", "阳性 F1": "pos_residue_f1", "阳性 IoU": "pos_residue_iou",
                  "实例 F1": "instance_matched_f1_05", "拒答 F1": "abstention_f1",
                  "硬负例 FPR": "fpr_hard", "易负例 FPR": "fpr_easy",
                  "E2E F1": "e2e_f1", "E2E IoU": "e2e_iou"},
    "discovery": {"n": "n", "P": "loc_disc_precision", "R": "loc_disc_recall", "F1": "loc_disc_f1",
                  "原始 P": "raw_loc_disc_precision", "原始 F1": "raw_loc_disc_f1",
                  "并集 IoU": "protein_union_iou", "匹配对数": "matched_pairs_n",
                  "BioBERT F1": "matched_biobert_f1", "ROUGE-L": "matched_rouge_l"},
}


def summary_md(metrics, model):
    def fmt(value):
        if value is None:
            return "—"
        return str(value) if isinstance(value, int) else f"{value:.4f}"

    lines = [f"# {md(model)}", "", "实例匹配阈值为 IoU ≥ 0.5。— 表示未计算或无适用样本。"]
    for task, splits in metrics.items():
        columns = _COLUMNS[task]
        lines.extend(["", f"## {task.title()}", "", "| 数据集 | 分层 | " + " | ".join(columns) + " |",
                      "|" + " --- |" * (len(columns) + 2)])
        for split, groups in splits.items():
            for key in ("overall", "low_le30", "experimental_gold"):
                if key in groups:
                    values = [fmt(groups[key][col]) for col in columns.values()]
                    lines.append(f"| {split} | {key} | " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def prediction_files(src, tasks, splits):
    if src.is_file():
        for task in tasks:
            for split in splits:
                if src.name in (f"{task}_{split}.jsonl", f"{task}_{split}.jsonl.gz"):
                    yield task, split, src
                    return
        if len(splits) == 1:
            task = next(jsonl(src), {}).get("task")
            if task in tasks:
                yield task, splits[0], src
                return
        raise ValueError("Specify the matching --tasks and --splits for a custom prediction filename")
    for task in tasks:
        for split in splits:
            for ext in (".jsonl", ".jsonl.gz"):
                path = src / f"{task}_{split}{ext}"
                if path.is_file():
                    yield task, split, path
                    break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", required=True, type=Path, help="Directory or one JSONL[.gz] file")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_v2_swissprot/05_tasks")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--splits", nargs="+", choices=SPLITS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--skip-bertscore", action="store_true")
    parser.add_argument("--biobert-model", type=Path)
    parser.add_argument("--biobert-num-layers", type=int, default=24)
    parser.add_argument("--biobert-batch-size", type=int, default=64)
    parser.add_argument("--biobert-device")
    parser.add_argument("--model-name")
    parser.add_argument("--max-samples", type=int, help="First N truth rows per task/split")
    args = parser.parse_args(argv)
    if args.biobert_batch_size < 1 or (args.max_samples is not None and args.max_samples < 1):
        parser.error("Batch size and sample limit must be positive")
    src = args.pred_dir.resolve()
    folder = src.parent if src.is_file() else src
    out = args.output_dir or folder
    model = args.model_name or folder.name
    splits = args.splits or (SPLITS if src.is_file() else SPLITS[:2])
    jobs = list(prediction_files(src, args.tasks, splits))
    if not jobs:
        parser.error(f"No prediction file for {args.tasks} / {splits} in {src}")

    metrics, samples = {}, {}
    scorer = None
    for task, split, path in jobs:
        if task != "grounding" and not args.skip_bertscore and scorer is None:
            scorer = BioBERTScorer(args.biobert_model, args.biobert_num_layers,
                                   args.biobert_batch_size, args.biobert_device)
        rows = aligned(path, args.data_dir, task, split, args.max_samples)
        result, selected = evaluate(task, rows, scorer)
        metrics.setdefault(task, {})[split] = result
        if selected:
            samples[task, split] = selected

    names = {}
    if samples:
        needed = {(split, row["uid"]) for (_, split), items in samples.items() for row, *_ in items}
        for seq in jsonl(args.data_dir / "sequences.jsonl.gz"):
            key = seq["split"], seq["uid"]
            if key in needed:
                names[key] = seq["protein_name"]
                if len(names) == len(needed):
                    break
        if needed - names.keys():
            raise ValueError(f"Missing sequence metadata for {next(iter(needed - names.keys()))}")
    summary = summary_md(metrics, model)
    out.mkdir(parents=True, exist_ok=True)
    for (task, split), items in samples.items():
        report = samples_md(task, split, items, names, model)
        (out / f"samples_{task}_{split}.md").write_text(report, encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
