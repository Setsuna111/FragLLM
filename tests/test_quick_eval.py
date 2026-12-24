"""CPU-only quick evaluation tests. All model weights and input rows are local fixtures."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from eval_v2 import quick_eval as qe


def inst(*spans, text=""):
    return dict(spans=list(spans), text=text, score=1.0)


def sample(task, targets, predictions, *, reject=False, negative=None, ignore=(), **extra):
    row = dict(task=task, sample_id="sample", split="val", uid="U", length=100,
               target_instances=targets, num_targets=len(targets), is_positive=bool(targets),
               negative_type=negative, ignore_instances=list(ignore), homology_tier="low_le30")
    if task == "referring":
        row.update(spans=[[0, 1]], ft_type="domain", is_discontinuous=False)
    row.update(extra)
    pred = dict(task=task, uid="U", sample_id="sample", pred_abstain=reject,
                pred_instances=predictions, abstain_score=float(reject))
    return row, pred


def ground(targets, predictions, **kwargs):
    return sample("grounding", targets, predictions, **kwargs)


def overall(rows):
    return qe.evaluate(rows[0][0]["task"], rows)[0]["overall"]


HARD, EASY = "hard_same_family", "easy_cross_family"
SITE = inst([3, 4])
MISS = inst([4, 5])


@pytest.mark.parametrize("instances,reject", [([], False), ([inst()], False), ([SITE], True), ([], True)])
def test_empty_or_explicit_rejection(instances, reject):
    rows = [ground([SITE], instances, reject=reject), ground([MISS], instances, reject=reject),
            ground([], instances, reject=reject, negative=HARD)]
    m = overall(rows)
    assert (m["n"], m["pos_n"], m["neg_n"]) == (3, 2, 1)
    assert m["pos_residue_f1"] == m["pos_residue_iou"] == m["instance_matched_f1_05"] == 0
    assert m["e2e_f1"] == m["e2e_iou"] == m["abstention_precision"] == 1 / 3
    assert m["abstention_recall"] == m["specificity_hard"] == 1
    assert m["abstention_f1"] == 0.5 and m["fpr_hard"] == 0 and m["fpr_easy"] is None


def test_all_false_positives():
    m = overall([ground([SITE], [MISS]), ground([], [MISS], negative=EASY),
                 ground([], [MISS], negative=HARD)])
    assert m["e2e_f1"] == m["e2e_iou"] == m["specificity_hard"] == 0
    assert m["abstention_f1"] == m["abstention_recall"] == m["abstention_precision"] == 0
    assert m["fpr_hard"] == m["fpr_easy"] == 1


def test_hard_easy_and_e2e():
    rows = [ground([], [SITE], negative=HARD), ground([], [], negative=HARD),
            ground([], [], negative=EASY), ground([], [], negative=EASY),
            ground([], [SITE], negative=EASY), ground([SITE], [inst([3, 5])]),
            ground([MISS], [])]
    m = overall(rows)
    assert m["fpr_hard"] == m["specificity_hard"] == 1 / 2 and m["fpr_easy"] == 1 / 3
    assert m["abstention_precision"] == 3 / 4 and m["abstention_recall"] == 3 / 5
    assert m["abstention_f1"] == 6 / 9
    assert m["e2e_f1"] == pytest.approx((3 + 2 / 3) / 7)
    assert m["e2e_iou"] == 3.5 / 7


@pytest.mark.parametrize("prediction,expected", [(SITE, 1), (MISS, 0)])
def test_one_residue_exact(prediction, expected):
    m = overall([ground([SITE], [prediction])])
    assert m["short_1_5_n"] == 1 and m["discontinuous_n"] == 0
    assert m["short_1_5_residue_f1"] == m["short_1_5_residue_iou"] == expected
    assert m["pos_residue_f1"] == m["instance_matched_f1_05"] == expected
    assert m["discontinuous_residue_iou"] is None and m["fpr_hard"] is None


def test_discontinuous_and_multi_target_union():
    # Gold {0, 3, 4, 9, 10}, prediction {0, 3, 9, 10, 11}. Overlaps count only once.
    row = ground([inst([0, 1], [3, 5]), inst([9, 11])],
                 [inst([0, 1], [3, 4]), inst([9, 12]), inst([9, 10])])
    m = overall([row])
    assert m["short_1_5_n"] == m["multi_target_n"] == m["discontinuous_n"] == 1
    assert m["pos_residue_f1"] == m["discontinuous_residue_f1"] == 4 / 5
    assert m["short_1_5_residue_iou"] == m["discontinuous_residue_iou"] == 4 / 6
    assert m["multi_target_instance_matched_f1_05"] == 4 / 5
    m = overall([row, ground([inst([1, 7])], [], has_discontinuous_target=True)])
    assert m["discontinuous_n"] == 2 and m["short_1_5_n"] == 1
    assert m["instance_matched_f1_05"] == 4 / 6 and m["pos_residue_f1"] == 0.4


def test_hungarian_beats_greedy_and_pairs_text():
    # IoU [[.8, .6], [.625, .1]]: choosing .8 first would lose the second TP.
    targets = [dict(spans=[[0, 8]], referring_description="first"),
               dict(spans=[[4, 10]], referring_description="second", is_experimental_gold=True)]
    preds = [inst([0, 10], text="second"), inst([0, 5], text="first")]
    row, pred = sample("discovery", targets, preds)
    metrics, selected = qe.evaluate("discovery", [(row, pred)])
    m = metrics["overall"]
    assert selected[0][2] == {0: 1, 1: 0}
    assert m == metrics["experimental_gold"] == metrics["low_le30"]
    assert m["matched_pairs_n"] == 2 and m["matched_rouge_l"] == m["loc_disc_f1"] == 1
    assert m["matched_biobert_f1"] is None


def test_exemption_only_for_non_tp_and_raw_union():
    targets = [dict(spans=[[1, 3]], referring_description="ATP")]
    preds = [inst([1, 2], text="ATP"), inst([6, 7]), inst([6, 8]), inst([10, 11])]
    m = overall([sample("discovery", targets, preds, ignore=[inst([1, 2]), inst([6, 8])])])
    assert m["tp_n"] == m["fp_n"] == 1 and m["fn_n"] == 0
    assert m["exempt_fp_n"] == 2 and m["raw_fp_n"] == 3
    assert m["loc_disc_precision"] == 1 / 2 and m["raw_loc_disc_precision"] == 1 / 4
    assert m["loc_disc_recall"] == m["raw_loc_disc_recall"] == 1
    assert m["loc_disc_f1"] == 2 / 3 and m["raw_loc_disc_f1"] == 2 / 5
    assert m["protein_union_iou"] == 1 / 5 and m["matched_rouge_l"] == 1


def test_low_iou_assignment_can_be_exempt_and_no_text_support():
    row = sample("discovery", [inst([0, 5])], [inst([4, 6])], ignore=[inst([4, 6])])
    m = overall([row, sample("discovery", [SITE], [])])
    assert m["matched_pairs_n"] == m["fp_n"] == m["loc_disc_precision"] == 0
    assert m["raw_fp_n"] == m["exempt_fp_n"] == 1 and m["fn_n"] == 2
    assert m["matched_rouge_l"] is None and m["loc_disc_f1"] == 0


@pytest.mark.parametrize("name,alias", [
    ("Zn(2+)", "zinc ion"), ("Zn(2+)", "Zn2+"), ("Mg(2+)", "magnesium"), ("Ca(2+)", "Ca²⁺"),
    ("Fe(3+)", "iron"), ("Fe(2+)", "ferrous"), ("Mn(2+)", "manganese"), ("Cu(2+)", "copper"),
    ("Na(+)", "sodium"), ("K(+)", "potassium"), ("NAD(+)", "NAD+"), ("NADP(+)", "NADP+"),
    ("ATP", "adenosine 5'-triphosphate"), ("GTP", "gtp"), ("GDP", "guanosine diphosphate"),
    ("ADP", "adenosine diphosphate"), ("AMP", "AMP"), ("FAD", "flavin adenine dinucleotide"),
    ("FMN", "flavin mononucleotide"), ("heme", "haem"), ("SAM", "S-adenosyl-L-methionine"),
    ("S-adenosyl-L-methionine", "SAM"), ("pyridoxal 5'-phosphate", "PLP"),
    ("PLP", "pyridoxal 5’-phosphate"), ("CoA", "coenzyme A"), ("Fe-S", "iron-sulfur"),
    ("(6S)-5,6,7,8-tetrahydrofolate", "(6S)-5,6,7,8-tetrahydrofolate"),
])
def test_ligand_aliases(name, alias):
    assert qe.ligand_match("Binds " + alias + ".", name)


@pytest.mark.parametrize("text", [
    "does not bind ATP", "do not bind ATP", "no ATP site", "lack of ATP", "lacks ATP affinity",
    "unable to bind ATP", "cannot coordinate ATP", "without ATP", "absent ATP binding",
    "non-binding ATP site", "lost the ability to bind ATP", "ATP binding is absent",
    "ATP is not bound", "ATP-binding activity is lost", "doesn't bind ATP",
    "ATP cannot be bound", "ATP binding is not supported", "ATP is not a ligand",
    "ATP binding has been abolished", "non‑binding ATP site", "does not bind ATP, ATP or GTP",
    "binds ATPase", "binds dATP", "binds zinc but not ATP",
])
def test_ligand_no_false_hit(text):
    assert not qe.ligand_match(text, "ATP")


def test_ligand_clause_boundaries_and_denominator():
    assert qe.ligand_match("Does not bind ATP but binds Zn2+.", "Zn(2+)")
    assert qe.ligand_match("No zinc. Binds ATP.", "ATP")
    assert qe.ligand_match("Lacks zinc, binds ATP.", "ATP")
    assert not qe.ligand_match("NADP+", "NAD(+)")
    assert not qe.ligand_match("NADPH", "NADP(+)")
    assert qe.ligand_match("CHEBI:123", "", "CHEBI:123")
    rows = [sample("referring", [], [inst(text="binds ATP")], ligand_id="CHEBI:30616",
                   referring_description="binds ATP"),
            sample("referring", [], [], referring_description="example", ligand_name="ATP"),
            sample("referring", [], [], referring_description="example")]
    for i, (row, pred) in enumerate(rows):
        row["sample_id"] = pred["sample_id"] = f"ref_{i}"
    m = overall(rows)
    assert m["ligand_n"] == 2 and m["ligand_acc"] == 0.5
    assert m["non_empty_rate"] == m["rouge_l"] == 1 / 3 and m["biobert_f1"] is None


def test_sampling_filters_enzyme_inactivity():
    assert qe._INACTIVE.search("A catalytically inactive protein kinase.")
    assert qe._INACTIVE.search("The pseudokinase domain.")
    assert not qe._INACTIVE.search("Pseudomonas pseudouridine synthase.")


def test_rouge():
    assert qe.rouge_l("A-B: 123", "a b 123") == 1
    assert qe.rouge_l("", "a") == qe.rouge_l("b", "") == qe.rouge_l("", "") == 0
    assert qe.rouge_l("a b a", "a a b c") == 4 / 7


def test_biobert_local_model(tmp_path, monkeypatch):
    import torch
    from transformers import BertConfig, BertModel, BertTokenizer

    torch.manual_seed(7)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "ATP", "binds", "zinc", "ion"]
    tokenizer = BertTokenizer(vocab={word: i for i, word in enumerate(vocab)}, do_lower_case=False)
    tokenizer.save_pretrained(tmp_path)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                     num_hidden_layers=2, num_attention_heads=2)
    BertModel(cfg).save_pretrained(tmp_path)
    monkeypatch.setenv("FRAGLLM_BIOBERT_PATH", str(tmp_path))
    scorer = qe.BioBERTScorer(num_layers=1, batch_size=4, device="cpu")
    pairs = [("binds ATP", "binds ATP"), ("", "ATP"), ("[CLS]", "[CLS]"), ("[PAD]", "ion"),
             ("ATP", "binds zinc ion"), ("binds zinc", "zinc"), ("ATP", ""),
             ("[MASK]", "[SEP]"), ("ATP " * 510 + "zinc", "ATP " * 510)]
    result = scorer.score(pairs)
    assert result[:4] == [1, 0, 0, 0] and result[6:8] == [0, 0]
    assert result[-1] == pytest.approx(1, abs=1e-6)
    assert 0 < result[4] < 1
    assert result == pytest.approx([scorer.score([pair])[0] for pair in pairs], abs=1e-6)
    # Independent unpadded reference for an unequal pair, using the requested hidden layer.
    with torch.inference_mode():
        def vectors(s):
            batch = tokenizer(s, return_tensors="pt")
            h = scorer.model(**batch, output_hidden_states=True).hidden_states[1][0, 1:-1]
            return torch.nn.functional.normalize(h, dim=-1)

        sim = vectors("ATP") @ vectors("binds zinc ion").T
        p, r = sim.max(1).values.mean(), sim.max(0).values.mean()
        assert result[4] == pytest.approx((2 * p * r / (p + r)).item(), abs=1e-6)
    targets = [dict(spans=[[0, 1]], referring_description="binds zinc ion")]
    rows = [sample("discovery", targets, [inst([0, 1], text="ATP")])]
    m = qe.evaluate("discovery", rows, scorer)[0]
    assert m["overall"]["matched_biobert_f1"] == pytest.approx(result[4], abs=1e-6)
    with pytest.raises(ValueError, match="Hidden layer"):
        qe.BioBERTScorer(tmp_path, num_layers=3)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row), file=f)


@pytest.fixture
def files(tmp_path):
    data, pred_dir = tmp_path / "data", tmp_path / "run"
    seqs = []
    for split in ("val", "test", "temporal_new"):
        for task in qe.TASKS:
            if split == "temporal_new" and task != "referring":
                continue
            truth, preds = [], []
            for i in range(30):
                uid = f"U{i}"
                tier = ("low_le30", "mid_30_50", "high_gt50")[i % 3]
                desc = "inactive pseudoenzyme" if i % 4 == 3 else "binds ATP"
                target = dict(spans=[[0, 1]], referring_description=desc, is_experimental_gold=i % 4 == 1)
                targets, predictions = [target], [inst([0, 1], text=desc)]
                if task == "discovery" and i % 4 == 2:
                    targets.append(dict(target, spans=[[2, 3]]))
                    predictions.append(inst([2, 3], text=desc))
                if task == "discovery":
                    predictions.extend([inst([5, 6], text="ignored"), inst([7, 8], text="extra")])
                if task == "referring":
                    targets, predictions = [], [inst(text=desc)]
                    seqs.append(dict(split=split, uid=uid, length=100, protein_name=f"Protein | {uid}"))
                if task == "grounding":
                    predictions = [inst([0, 1])]
                sid = f"{task}_{uid}"
                row, pred = sample(task, targets, predictions, split=split, uid=uid, sample_id=sid,
                                   homology_tier=tier, max_fident_to_train=0.3, ignore=[inst([5, 6])])
                if task == "referring":
                    row.update(target, ft_type="domain", is_discontinuous=i % 4 == 2)
                    if row["is_discontinuous"]:
                        row["spans"] = [[0, 1], [4, 5]]
                elif task == "grounding":
                    row["has_experimental_gold_target"] = target["is_experimental_gold"]
                pred.update(uid=uid, sample_id=sid)
                truth.append(row)
                preds.append(pred)
            write_jsonl(data / task / f"{split}.jsonl.gz", truth)
            ext = ".jsonl.gz" if task == "discovery" else ".jsonl"
            write_jsonl(pred_dir / f"{task}_{split}{ext}", reversed(preds))
    write_jsonl(data / "sequences.jsonl.gz", seqs)
    return data, pred_dir


def test_cli_reports_and_default_splits(files):
    data, pred = files
    command = [sys.executable, qe.__file__, "--data-dir", str(data), "--pred-dir", str(pred),
               "--skip-bertscore", "--model-name", "baseline"]
    run = subprocess.run(command, check=True, text=True, capture_output=True,
                         env=dict(os.environ, HF_HUB_OFFLINE="1"))
    summary = (pred / "summary.md").read_text()
    assert run.stdout == summary and "# baseline" in summary
    assert "原始 P" in summary and "原始 F1" in summary and "experimental_gold" in summary
    metrics = json.loads((pred / "metrics.json").read_text())
    json.dumps(metrics, allow_nan=False)
    assert set(metrics) == set(qe.TASKS) and set(metrics["grounding"]) == {"test"}
    for task in qe.TASKS:
        m = metrics[task]["test"]
        assert set(m) == {"overall", "low_le30", "mid_30_50", "high_gt50", "experimental_gold"}
        assert m["overall"]["n"] == 30 and m["experimental_gold"]["n"] == 8
    assert metrics["referring"]["temporal_new"]["low_le30"]["n"] == 10
    assert metrics["referring"]["test"]["overall"]["biobert_f1"] is None
    assert metrics["grounding"]["test"]["overall"]["e2e_f1"] == 1
    assert metrics["discovery"]["test"]["overall"]["exempt_fp_n"] == 30
    ref = (pred / "samples_referring_test.md").read_text()
    assert ref.count("\n## ") == 20 and "inactive pseudoenzyme" in ref and "[4, 5]" in ref
    assert "Protein &#124;" in ref and "low_le30" in ref and "实验金标准=是" in ref
    assert (pred / "samples_referring_temporal_new.md").is_file()
    disc = (pred / "samples_discovery_test.md").read_text()
    assert disc.count("\n## ") == 15 and "T2" in disc and "100 aa" in disc
    assert "豁免 FP" in disc and "| FP |" in disc and "| TP |" in disc
    assert "low_le30" in disc and "实验金标准=是" in disc
    qe.main(command[2:])
    assert ref == (pred / "samples_referring_test.md").read_text()
    assert disc == (pred / "samples_discovery_test.md").read_text()


@pytest.mark.parametrize("task", qe.TASKS)
def test_single_file_subset_and_limit(files, tmp_path, task):
    data, pred = files
    path = next(pred.glob(f"{task}_val.jsonl*"))
    args = ["--data-dir", str(data), "--output-dir", str(tmp_path), "--max-samples", "2"]
    if task != "grounding":
        args.append("--skip-bertscore")
    for src in (pred, path):
        qe.main([*args, "--pred-dir", str(src), "--tasks", task, "--splits", "val"])
        m = json.loads((tmp_path / "metrics.json").read_text())
        assert set(m) == {task} and m[task]["val"]["overall"]["n"] == 2
    qe.main([*args, "--pred-dir", str(path)])
    assert "val" in json.loads((tmp_path / "metrics.json").read_text())[task]


def test_custom_file_infers_task(files, tmp_path):
    data, pred = files
    path = pred / "baseline.jsonl"
    path.write_bytes((pred / "referring_val.jsonl").read_bytes())
    qe.main(["--pred-dir", str(path), "--splits", "val", "--data-dir", str(data),
             "--skip-bertscore", "--output-dir", str(tmp_path)])
    result = json.loads((tmp_path / "metrics.json").read_text())
    assert set(result) == {"referring"} and result["referring"]["val"]["overall"]["rouge_l"] == 1


@pytest.mark.parametrize("problem", ["duplicate", "missing", "extra", "uid", "task"])
def test_invalid_alignment(files, problem):
    data, pred = files
    path = pred / "referring_val.jsonl"
    rows = list(qe.jsonl(path))
    if problem == "duplicate":
        rows.append(rows[0])
    elif problem == "missing":
        rows.pop()
    elif problem == "extra":
        rows.append(dict(rows[0], sample_id="unknown"))
    else:
        rows[0][problem] = "wrong"
    write_jsonl(path, rows)
    with pytest.raises(ValueError):
        list(qe.aligned(path, data, "referring", "val", None))


@pytest.mark.parametrize("span", [[3, 3], [-1, 3], [1, 101], [1.5, 2]])
def test_invalid_coordinates(span):
    with pytest.raises(ValueError, match="half-open"):
        overall([ground([SITE], [inst(span)])])
