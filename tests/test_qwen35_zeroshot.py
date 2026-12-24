"""Offline coverage with the actual tokenizer, synthetic inputs and CPU-only generation doubles."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch

from baselines_v2 import run_qwen35_zeroshot as q
from eval_v2 import quick_eval


@pytest.fixture(scope="module")
def tok():
    return q.load_tokenizer(q.default_qwen_path())


def test_numbered_and_centered_coordinates():
    assert q.numbered("MSLEQKKGADIISKILQIQNH") == "1:MSLEQKKGAD 11:IISKILQIQN 21:H"
    seq = "M" * 146 + "H" + "K" * 25 + "D" + "G" * 22 + "S" + "W" * 199
    row = dict(task="referring", spans=[[146, 147], [172, 173], [195, 196]], length=len(seq))
    assert q.window(row, 60) == (141, 201)
    content = q.prompt(row, seq, 60)
    assert "142..201 of 395" in content and "142:MMMMMHKKKK 152:" in content
    assert "147(H), 173(D), 196(S)" in content
    assert "1-based inclusive" in content
    row["spans"] = [[10, 84]]
    assert "11-84 (74 aa): " + "M" * 74 in q.prompt(row, seq, 100)


def test_target_wider_than_window_or_gap():
    row = dict(task="referring", length=40000, spans=[[100, 20000]])
    text = q.prompt(row, "A" * 40000, 2048)
    assert "9027..11074 of 40000" in text and "9027-11074 (2048 aa)" in text
    assert "A" * 2049 not in text
    row["spans"] = [[9, 10], [39999, 40000]]
    text = q.prompt(row, "C" * 40000, 2048)
    assert "visible part only" in text
    assert "10(C)" in text or "40000(C)" in text


@pytest.mark.parametrize("task", ["grounding", "discovery"])
def test_prefix_window_and_no_label_leakage(task):
    row = dict(task=task, grounding_query="Ligand site?", length=30000,
               target_instances="HIDDEN", referring_description="HIDDEN", protein_name="HIDDEN")
    text = q.prompt(row, "G" * 2048 + "M" * (30000 - 2048), 2048)
    assert "1..2048 of 30000" in text and "2041:GGGGGGGG\n" in text
    assert "HIDDEN" not in text and ("Ligand site?" in text) == (task == "grounding")
    assert ("abstain" in text) == (task == "grounding")


def test_local_no_think_template(tok):
    prompt = q.chat_prompt(tok, "Protein")
    tail = prompt[prompt.rfind("<|im_start|>"):]
    print("enable_thinking=False", repr(tail))
    assert tail == "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert tok.padding_side == "left" and tok.pad_token_id is not None
    enabled = tok.apply_chat_template([dict(role="user", content="Protein")],
                                      tokenize=False, add_generation_prompt=True, enable_thinking=True)
    assert enabled.endswith("<think>\n") and not prompt.endswith("<think>\n")


def test_template_guard_and_padding_fallback(monkeypatch):
    from transformers import AutoTokenizer

    class Tokenizer:
        pad_token_id = None
        eos_token_id = 12

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return q.NO_THINK

    fake = Tokenizer()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: fake)
    assert q.load_tokenizer("local").pad_token_id == 12
    fake.apply_chat_template = lambda *a, **kw: "<think>\n"
    with pytest.raises(RuntimeError, match="no-thinking"):
        q.chat_prompt(fake, "Test")


def test_greedy_left_pad_eos_and_think_count(tok):
    model = SimpleNamespace(device="cpu", config=SimpleNamespace(eos_token_id=tok.pad_token_id))
    a = tok.encode("A", add_special_tokens=False)
    b = tok.encode("<think>draft</think>Answer", add_special_tokens=False)

    def fake_generate(input_ids, attention_mask, **kwargs):
        assert input_ids.tolist() == [[tok.pad_token_id, 2], [3, 4]]
        assert attention_mask.tolist() == [[0, 1], [1, 1]]
        assert kwargs["max_new_tokens"] == 160 and kwargs["use_cache"] and not kwargs["do_sample"]
        assert kwargs["temperature"] is None and kwargs["top_p"] is None
        assert set(kwargs["eos_token_id"]) == {tok.eos_token_id, tok.pad_token_id}
        tails = [a + [tok.eos_token_id] + [tok.pad_token_id] * (len(b)-len(a)),
                 b + [tok.pad_token_id]]
        return torch.cat([input_ids, torch.tensor(tails)], dim=1)

    model.generate = fake_generate
    outputs = q.generate(model, tok, [[2], [3, 4]], 160)
    assert outputs == [("A", len(a)+1), ("<think>draft</think>Answer", len(b)+1)]
    body, stats = q.parse_output("referring", outputs[1][0], 100, outputs[1][1])
    assert stats["think_tag_hits"] == 1 and body["pred_instances"][0]["text"] == "Answer"


@pytest.mark.parametrize("value, expected", [
    ([147, 147], [[146, 147]]), (147, [[146, 147]]), ("147", [[146, 147]]),
    ("147-150", [[146, 150]]), ([[1, 1], [200, 200]], [[0, 1], [199, 200]]),
    ([[8, 10], "4-7", [7, 9], [4, 7], 12, 12], [[3, 10], [11, 12]]),
    ([[201, 201], [0, 1], [-2, 6], [8, 7], [1, 201], [False, 1], 1.5, {}, "1.5"], []),
    (["-1", "5-0", "9-2", "0", "5e1", None, True, [1, 3, 4]], []),
])
def test_span_normalization(value, expected):
    assert q.normalize_spans(value, 200) == expected


def test_referring_cleanup():
    body, stats = q.parse_output("referring", " <think>draft</think>\n```text\nBinds Zn.\n``` ", 4, 17)
    assert body == dict(pred_instances=[dict(spans=[], text="Binds Zn.", score=1.)],
                        pred_abstain=False, abstain_score=0.)
    assert stats["think_tag_hits"] == stats["parsed_ok"] == 1
    body, stats = q.parse_output("referring", "<think>truncated", 4, 160)
    assert stats["empty_outputs"] == 1 and not stats["parsed_ok"]
    assert body["pred_instances"][0]["text"] == ""


def test_json_fences_abstention_and_prose():
    reject = '{"abstain":true,"instances":[]}'
    for raw in [reject, "```json\n" + reject + "\n```"]:
        body, stats = q.parse_output("grounding", raw, 5, 10)
        assert body["pred_abstain"] and body["abstain_score"] == 1.
        assert stats["strict_json_ok"] == stats["parsed_ok"] == 1
    raw = 'Answer: ```json\n[{"spans":[[1,2],3,"4-5",[0,7]]}]\n```\nDone'
    body, stats = q.parse_output("grounding", raw, 5, 12)
    assert body["pred_instances"] == [dict(spans=[[0, 5]], text="", score=1.)]
    assert not body["pred_abstain"] and not stats["strict_json_ok"] and stats["salvaged_json_ok"]
    body, stats = q.parse_output("discovery", '{"instances":[]}', 5, 3)
    assert stats["parsed_ok"] and not body["pred_abstain"]


def test_discovery_truncation_escaped_braces_and_partial_first():
    complete = [dict(spans="8", text='Binds "}" here.'), dict(spans=[1, 3], text="Catalysis")]
    raw = '{"instances": [' + ", ".join(map(json.dumps, complete)) + ', {"spans":[[5,6]],"text":"cut'
    body, stats = q.parse_output("discovery", raw, 10, 512)
    assert not stats["strict_json_ok"] and stats["salvaged_json_ok"] == stats["parsed_ok"] == 1
    assert body["pred_instances"] == [dict(spans=[[0, 3]], text="Catalysis", score=1.),
                                      dict(spans=[[7, 8]], text='Binds "}" here.', score=1.)]
    body, stats = q.parse_output("discovery", '{"instances":[{"spans":[[2,3]],"text":"cut', 5, 512)
    assert not body["pred_instances"] and not stats["parsed_ok"]


def test_invalid_unicode_does_not_reach_utf8_report():
    bad = r'{"instances":[{"spans":1,"text":"\ud800"}]}'
    body, stats = q.parse_output("discovery", bad, 100, 10)
    assert not body["pred_instances"] and not stats["parsed_ok"]


@pytest.mark.parametrize("raw", ["", "garbage", "{", "{}", "null", '{"instances":[{},null]}',
                                 '{"instances":[{"spans":[0,2],"text":"Bad"}]}',
                                 '{"instances":[{"spans":[[1,2]],"text":"cut'])
def test_safe_fallback(raw):
    for task in ("grounding", "discovery"):
        body, stats = q.parse_output(task, raw, 20, 128)
        assert not body["pred_instances"] and body["pred_abstain"] == (task == "grounding")
        assert not stats["parsed_ok"] and bool(stats["empty_outputs"]) == (not raw)


def test_length_buckets_and_stratification():
    pairs = [(None, range(n)) for n in (80, 100, 110, 401)]
    assert q.batch_size(pairs, 0, 32, 320) == 2
    assert q.batch_size(pairs, 0, 2, 10000) == 2
    assert q.batch_size(pairs, 3, 32, 320) == 1
    rows = [{"length": n} for n in reversed(range(100))]
    assert [r["length"] for r in q.length_sample(rows, 5)] == [10, 30, 50, 70, 90]
    assert q.parse_args([]).limits == {"referring": 160, "grounding": 128, "discovery": 512}


def test_oom_retries_without_loss(monkeypatch, tok):
    rows = [dict(task="discovery", uid=str(n), sample_id=str(n), length=n)
            for n in (200, 60, 100, 30, 80)]
    calls = []

    def mock_generate(model, tokenizer, ids, limit):
        calls.append(len(ids))
        if len(ids) > 2:
            raise torch.cuda.OutOfMemoryError()
        assert limit == 77
        return [('{"instances":[]}', 3)] * len(ids)

    monkeypatch.setattr(q, "generate", mock_generate)
    args = q.parse_args(["--max-new-tokens-discovery", "77"])
    seqs = {r["uid"]: "M" * r["length"] for r in rows}
    batches = q.infer_batches(args, "discovery", rows, seqs, tok, None)
    assert [pred["uid"] for batch in batches for pred, _ in batch] == ["30", "60", "80", "100", "200"]
    assert calls == [5, 2, 2, 1]


def write_gzip(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(q.line(r) for r in rows)


def synthetic(root, n=8):
    sequences = []
    for split in q.SPLITS:
        by_task = {task: [] for task in q.LIMITS}
        for i in range(n):
            length = (n-i) * 20
            uid = f"p{i}"
            sequences.append(dict(split=split, uid=uid, protein_name="Synthetic", sequence="A" * length))
            target = dict(spans=[[1, 3]], referring_description="Binds zinc.")
            for task in by_task:
                row = dict(task=task, split=split, sample_id=f"{task}-{split}-{i}",
                           uid=uid, length=length, homology_tier="low_le30")
                if task == "referring":
                    row.update(**target, ft_type="SITE")
                else:
                    row["target_instances"] = [target]
                    if task == "grounding":
                        row.update(is_positive=True, grounding_query="Zinc site?")
                by_task[task].append(row)
        for task, rows in by_task.items():
            write_gzip(root / task / f"{split}.jsonl.gz", rows)
    write_gzip(root / "sequences.jsonl.gz", sequences)


@pytest.fixture
def work():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        yield root / "data", root / "pred"


def install_mock(monkeypatch, tok):
    calls = []
    answers = {
        2: "warmup", 160: "<think>draft</think>Binds zinc.",
        128: '{"abstain":false,"instances":[{"spans":[[2,3]]}]}',
        512: '{"instances":[{"spans":"2-3","text":"Binds zinc."},{"spans":[',
    }

    def fake(model, tokenizer, ids, limit):
        calls.extend([limit] * len(ids))
        return [(answers[limit], min(limit, 10))] * len(ids)

    monkeypatch.setattr(q, "load_tokenizer", lambda path: tok)
    monkeypatch.setattr(q, "load_model", lambda path: None)
    monkeypatch.setattr(q, "generate", fake)
    return calls


def test_resume_merge_and_quick_eval(work, tok, monkeypatch, capsys):
    data, out = work
    synthetic(data)
    calls = install_mock(monkeypatch, tok)
    common = ["--data-dir", str(data), "--output-dir", str(out), "--num-shards", "4"]
    for rank in range(4):
        q.main(common + ["--resume", "--shard-rank", str(rank)])
    assert len(calls) == 48
    assert "WARNING generated <think>" in capsys.readouterr().out
    path = out / "referring_test.rank0.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    assert [json.loads(s)["uid"] for s in lines] == ["p4", "p0"]
    # The metrics journal is one record ahead after a crash during the last write.
    path.write_bytes(lines[0] + lines[1][:17])
    other = out / "discovery_test.rank0.jsonl"
    other.write_bytes(other.read_bytes().rstrip(b"\n"))
    calls.clear()
    q.main(common + ["--resume"])
    assert calls == [160] and other.read_bytes().endswith(b"\n")
    monkeypatch.setattr(q, "load_model", lambda path: pytest.fail("Unexpected reload on completed shard"))
    q.main(common + ["--resume"])
    assert calls == [160] and path.read_bytes() == b"".join(lines)
    stats = json.loads((out / "format_stats_referring_test.rank0.json").read_text())
    assert stats["total"] == stats["think_tag_hits"] == 2
    q.main(common + ["--merge-shards"])
    report = json.loads((out / "format_stats.json").read_text())
    assert report["overall"] == dict(total=48, think_tag_hits=16, strict_json_ok=16,
                                     salvaged_json_ok=16, parsed_ok=48, empty_outputs=0,
                                     new_tokens=480, avg_new_tokens=10., format_compliance_rate=1.)
    for task in q.LIMITS:
        for split in q.SPLITS:
            predictions = (out / f"{task}_{split}.jsonl").read_text().splitlines()
            assert [json.loads(s)["uid"] for s in predictions] == [f"p{i}" for i in range(8)]
    quick_eval.main(["--data-dir", str(data), "--pred-dir", str(out), "--skip-bertscore",
                     "--tasks", *q.LIMITS, "--splits", *q.SPLITS, "--model-name", "Qwen3.5-9B Zero-Shot"])
    metrics = json.loads((out / "metrics.json").read_text())
    for split in q.SPLITS:
        for task, key in zip(q.LIMITS, ("rouge_l", "e2e_f1", "loc_disc_f1"), strict=True):
            overall = metrics[task][split]["overall"]
            assert overall["n"] == 8 and overall[key] == 1.
    assert "Qwen3.5-9B Zero-Shot" in (out / "summary.md").read_text()
    assert len(list(out.glob("samples_*.md"))) == 4

    # A failed merge must leave a previously published file untouched.
    dest = out / "referring_test.jsonl"
    original = dest.read_bytes()
    path.write_bytes(lines[0])
    with pytest.raises(ValueError, match="Incomplete"):
        q.main(common + ["--merge-shards"])
    assert dest.read_bytes() == original
    path.write_bytes(lines[0] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        q.main(common + ["--resume"])
    path.write_bytes(lines[0] + b"bad\n")
    with pytest.raises(ValueError):
        q.main(common + ["--resume"])
    path.write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match="Incompatible"):
        q.main(common + ["--resume", "--max-seq-len", "100"])


@pytest.mark.parametrize("error", ["uid", "span", "event"])
def test_merge_rejects_mismatched_artifacts(error, work, tok, monkeypatch):
    data, out = work
    synthetic(data, n=1)
    install_mock(monkeypatch, tok)
    cli = ["--data-dir", str(data), "--output-dir", str(out), "--tasks", "grounding", "--splits", "test"]
    q.main(cli)
    path, _, journal = q.shard_paths(q.parse_args(cli), "grounding", "test", 0)
    pred = json.loads(path.read_text())
    if error == "uid":
        pred["uid"] = "wrong-protein"
    elif error == "span":
        pred["pred_instances"][0]["spans"] = [[0, 21]]
    else:
        header, event = map(json.loads, journal.read_text().splitlines())
        event["new_tokens"] = 129
        journal.write_text(q.line(header) + q.line(event))
    path.write_text(q.line(pred))
    with pytest.raises(ValueError):
        q.main(cli + ["--merge-shards"])
    assert not (out / "grounding_test.jsonl").exists()


def test_sigterm_flushes_current_batch(work, tok, monkeypatch):
    data, out = work
    synthetic(data)
    install_mock(monkeypatch, tok)
    monkeypatch.setattr(q, "STOP", False)
    original = q.generate

    def interrupted(*args):
        q.request_stop(15, None)
        return original(*args)

    monkeypatch.setattr(q, "generate", interrupted)
    cli = ["--data-dir", str(data), "--output-dir", str(out), "--tasks", "grounding",
           "--splits", "test", "--max-batch-size", "3", "--resume"]
    with pytest.raises(SystemExit) as exc:
        q.main(cli)
    assert exc.value.code == 143
    path = out / "grounding_test.rank0.jsonl"
    assert len(path.read_text().splitlines()) == 3
    monkeypatch.setattr(q, "STOP", False)
    monkeypatch.setattr(q, "generate", original)
    q.main(cli)
    assert len({json.loads(s)["sample_id"] for s in path.read_text().splitlines()}) == 8


def test_benchmark_100_weighted_extrapolation(work, tok, monkeypatch, capsys):
    data, out = work
    synthetic(data, n=40)
    calls = install_mock(monkeypatch, tok)
    ticks = iter([0., 40., 40., 120., 120., 180.])
    monkeypatch.setattr(q, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2**30)
    q.main(["--data-dir", str(data), "--output-dir", str(out), "--benchmark-100"])
    assert [calls.count(t) for t in (160, 128, 512)] == [40, 40, 20]
    text = capsys.readouterr().out
    # 80 rows/task at 1, 2 and 3 seconds/row, respectively.
    assert "wall_hours=0.0333 gpu_hours=0.1333 <=20_GPU_hours=YES" in text
    assert '"peak_allocated_GiB": 1.0' in text and not out.exists()


@pytest.mark.parametrize("failure", [False, True])
def test_shell_stages_with_stub_processes(failure):
    # No Python executable or GPU invoked by the runner.
    stub = """
    mock_python() {
        echo "device=$CUDA_VISIBLE_DEVICES $*"
        if [[ "$fail" == yes && "$*" == *"--shard-rank 2"* ]]; then return 7; fi
        sleep 0.05
    }
    export -f mock_python
    FRAGLLM_PYTHON=mock_python CUDA_VISIBLE_DEVICES=4,5,6,7 bash "$1"
    """
    result = subprocess.run(["bash", "-c", stub, "test", str(Path(q.__file__).with_name(
        "run_qwen35_zeroshot_4gpu.sh"))], env={**os.environ, "fail": "yes" if failure else "no"},
        timeout=10, text=True, capture_output=True)
    if failure:
        assert result.returncode == 7 and "--merge-shards" not in result.stdout
        assert "QWEN35_ZEROSHOT_DONE" not in result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.count("--resume") == 4
        assert result.stdout.index("--merge-shards") < result.stdout.index("device=4 -u eval_v2/quick_eval.py")
        assert result.stdout.rstrip().endswith("QWEN35_ZEROSHOT_DONE")
