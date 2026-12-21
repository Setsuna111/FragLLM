"""Offline regression tests. All scratch files stay below the requested smoke directory."""
import ast
import gzip
import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, mock_open, patch

if __package__:
    from . import assemble_tasks as assemble
    from . import dedup_c70_mmseqs as dedup
    from . import llm_label_rewriter_and_validator as llm
    from . import parse_and_extract_swissprot as xml
    from . import split_dataset as split
else:
    import assemble_tasks as assemble
    import dedup_c70_mmseqs as dedup
    import llm_label_rewriter_and_validator as llm
    import parse_and_extract_swissprot as xml
    import split_dataset as split


BASE = Path(__file__).resolve().parents[1] / "analysis" / "1212analysis_1"
FIXTURES = BASE / "fixtures" / "sentinels"
SMOKE = BASE / "codex_runs" / "smoke_out"
LENGTHS = {"O00093": 463, "O14638": 875, "O15519": 480, "P08253": 660,
           "P11473": 427, "Q08209": 521, "Q7RTN6": 431}


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def keep(ft, desc, query, quote=""):
    return dict(instance_id=ft["instance_id"], status="KEEP", source_basis="FT_PLUS_CC" if quote else "FT_ONLY",
                evidence_quote=quote, referring_description=desc, grounding_query=query, rejection_reason="")


def insufficient(ft):
    return dict(instance_id=ft["instance_id"], status="INSUFFICIENT_EVIDENCE", source_basis="NONE",
                evidence_quote="", referring_description="", grounding_query="", rejection_reason="No local role.")


def subset(protein, *raw):
    return dict(protein, instances=[i for i in protein["instances"] if i["raw_ft_desc"] in raw])


def kinase_case(proteins):
    p = proteins["Q7RTN6"]
    return p, keep(p["instances"][0], "This protein kinase domain is predicted to be catalytically inactive.",
                   "Which region is predicted to be a catalytically inactive kinase domain?",
                   "The protein kinase domain is predicted to be catalytically inactive.")


class CompatibilityTests(unittest.TestCase):
    def test_python38_grammar(self):
        for name in ("__init__", "parse_and_extract_swissprot", "dedup_c70_mmseqs", "split_dataset",
                     "llm_label_rewriter_and_validator", "assemble_tasks", "test_pipeline_v2"):
            source = Path(__file__).with_name(name + ".py")
            with self.subTest(module=name):
                ast.parse(source.read_text(encoding="utf-8"), filename=str(source), feature_version=(3, 8))


class Workspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        SMOKE.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=str(SMOKE))
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        with redirect_stdout(io.StringIO()):
            xml.main(["--xml-inputs", str(FIXTURES), "--out-dir", str(cls.folder)])
        cls.data = cls.folder / "proteins_with_instances.jsonl.gz"
        cls.proteins = {p["uid"]: p for p in llm.read_jsonl(cls.data)}


class ExtractionTests(Workspace):
    def test_cli_outputs_and_counts(self):
        self.assertEqual({k: p["length"] for k, p in self.proteins.items()}, LENGTHS)
        expected = "".join(">%s\n%s\n" % (uid, p["sequence"]) for uid, p in self.proteins.items())
        for folder in [self.folder] + ([SMOKE] if (SMOKE / "extract_summary.json").exists() else []):
            with self.subTest(folder=folder):
                self.assertEqual(list(llm.read_jsonl(folder / self.data.name)), list(self.proteins.values()))
                self.assertEqual((folder / "sequences_with_instances.fasta").read_text(encoding="ascii"), expected)
                summary = json.loads((folder / "extract_summary.json").read_text(encoding="utf-8"))
                self.assertEqual([summary[k] for k in ("total_parsed", "unique_proteins", "valid_proteins",
                                  "total_instances", "discontinuous_instances", "experimental_gold_instances",
                                  "temporal_new_proteins")], [7, 7, 7, 66, 16, 31, 0])
                self.assertEqual(summary["ft_type_counts"], {
                    "active site": 4, "binding site": 16, "domain": 9, "region of interest": 23,
                    "short sequence motif": 4, "site": 3, "repeat": 4, "DNA-binding region": 1,
                    "zinc finger region": 2,
                })
        for uid, p in self.proteins.items():
            self.assertEqual(len(p["sequence"]), LENGTHS[uid])
            self.assertTrue(p["protein_name"] and p["entry_name"] and p["organism"])
            self.assertEqual([i["instance_id"] for i in p["instances"]],
                             [f"{uid}_inst_{i:02d}" for i in range(1, len(p["instances"]) + 1)])
            self.assertFalse(any(ft["raw_ft_desc"].lower() == "disordered" for ft in p["instances"]))

    def test_canonical_isoform_locations_before_pocket_merge(self):
        entry = xml.ET.fromstring("""<entry xmlns="http://uniprot.org/uniprot">
          <accession>X</accession><sequence>ACDEFGHIKL</sequence>
          <comment type="alternative products">
            <isoform><id>X-1</id><id>X-4</id><sequence type="displayed"/></isoform>
            <isoform><id>X-2</id><sequence type="described"/></isoform>
          </comment>
          <feature type="site"><location sequence="X-2"><position position="1"/></location></feature>
          <feature type="site"><location sequence=" X-1 "><position position="2"/></location></feature>
          <feature type="site"><location sequence="X"><position position="3"/></location></feature>
          <feature type="site"><location><position position="4"/></location></feature>
          <feature type="binding site" description="canonical"><ligand><name>ATP</name></ligand>
            <location sequence="X-4"><position position="5"/></location></feature>
          <feature type="binding site" description="other" evidence="1"><ligand><name>ATP</name></ligand>
            <location sequence="X-2"><begin position="6"/><end position="8"/></location></feature>
          <feature type="binding site"><ligand><name>ATP</name></ligand>
            <location><position position="9"/></location></feature>
          <evidence key="1" type="ECO:0000269"/>
        </entry>""")
        features = entry.findall("{*}feature")
        self.assertIsNone(xml.location(features[1], 10))
        self.assertEqual(xml.location(features[3], 10), [3, 4])
        instances = xml.parse_entry(entry)["instances"]
        self.assertEqual([ft["spans"] for ft in instances], [[[1, 2]], [[2, 3]], [[3, 4]], [[4, 5], [8, 9]]])
        pocket = instances[-1]
        self.assertEqual((pocket["ligand_name"], pocket["raw_ft_desc"]), ("ATP", "canonical"))
        self.assertEqual(pocket["eco_codes"], [])
        self.assertFalse(pocket["is_experimental_gold"])

    def test_vitamin_d_pockets(self):
        p = self.proteins["P11473"]
        self.assertEqual(p["protein_name"], "Vitamin D3 receptor")
        pockets = [i for i in p["instances"] if i["ft_type"] == "binding site"]
        self.assertEqual(len(pockets), 3)
        for label, positions in [("1", [24, 27, 41, 44]), ("2", [60, 66, 76, 79])]:
            zinc, = [i for i in pockets if i["ligand_name"] == "Zn(2+)" and i["ligand_label"] == label]
            self.assertEqual(zinc["spans"], [[n - 1, n] for n in positions])
            self.assertEqual(zinc["spans_1based_str"], ", ".join(map(str, positions)))
            self.assertEqual([p["sequence"][s:e] for s, e in zinc["spans"]], ["C"] * 4)
            self.assertEqual(zinc["ligand_id"], "CHEBI:29105")
            self.assertTrue(zinc["is_experimental_gold"])
        calcitriol, = [i for i in pockets if i["ligand_name"] == "calcitriol"]
        self.assertEqual(calcitriol["spans"], [[n-1, n] for n in (143, 237, 274, 278, 305, 397)])

    def test_cc_and_regulation(self):
        p = self.proteins["O14638"]
        self.assertEqual(len(subset(p, "SMB 1", "SMB 2")["instances"]), 2)
        self.assertTrue(any(i["ligand_name"] == "ATP" for i in p["instances"]))
        self.assertIn("ATP + H2O = AMP + diphosphate", " ".join(p["cc_texts"]["catalytic activity"]))
        self.assertIn("Cofactors: Zn(2+)", p["cc_texts"]["cofactor"])
        self.assertIn("Binds 2 zinc ions per subunit.", p["cc_texts"]["cofactor"])
        p = self.proteins["Q7RTN6"]
        self.assertEqual(subset(p, "Protein kinase")["instances"][0]["spans"], [[68, 379]])
        self.assertIn("catalytically inactive", " ".join(p["cc_texts"]["domain"]))
        p = self.proteins["Q08209"]
        self.assertEqual({i["ligand_name"]: len(i["spans"]) for i in p["instances"] if i["ligand_name"]},
                         {"Fe cation": 3, "Zn(2+)": 4})
        for raw, span in [("Calmodulin-binding", [391, 406]), ("Autoinhibitory segment", [406, 414]),
                          ("Autoinhibitory domain", [464, 487])]:
            self.assertEqual(subset(p, raw)["instances"][0]["spans"], [span])

    def test_plain_gzip_duplicates_locations_and_evidence(self):
        source = self.folder / "inputs"
        source.mkdir()
        features = []
        for pos, desc, part, code in [(5, "A", "X", 2), (1, "B", "X", 1), (2, "A", "X", 2),
                                      (1, "A", "Y", 2), (2, "A", "X", 2)]:
            features.append(f'<feature type="binding site" description="{desc}" evidence="{code} 9">'
                            f'<location><position position="{pos}"/></location><ligand><name> ATP </name>'
                            f'</ligand><ligandPart><name>{part}</name></ligandPart></feature>')
        for location in ('<position/>', '<position position="0"/>', '<position position="x"/>',
                         '<begin position="2"/><end position="1"/>', '<position position="6"/>',
                         '<begin position="2"/><end/>', '<begin position="2"/>'):
            features.append('<feature type="site"><location>' + location + '</location></feature>')
        for status in xml.UNCERTAIN:
            features.append(f'<feature type="site"><location><position position="1" status="{status}"/>'
                            '</location></feature>')
        for desc in ("", "Disordered region", "Disordered; binds ATP"):
            features.append(f'<feature type="region of interest" description="{desc}">'
                            '<location><position position="2"/></location></feature>')
        features += ['<feature type="binding site"><location><position position="3"/></location></feature>'] * 2
        body = """<uniprot><entry created="2025-01-01"><accession>X</accession><accession>Y</accession>
          <protein><submittedName><fullName>First</fullName></submittedName></protein>
          <comment type="catalytic activity"><text>Note</text><reaction><text>A = B</text></reaction>
          <physiologicalDirection value="left-to-right"/></comment><comment type="other"><text>no</text></comment>
          <dbReference type="Pfam" id="PF2"/><dbReference type="Pfam" id="PF2"/>
          <dbReference type="InterPro" id="I1"/><dbReference type="InterPro" id="I2"/>
          <evidence key="1" type="ECO:0007744"/><evidence key="2" type="ECO:0000250"/>
          %s<sequence>ac d
          ef</sequence></entry><entry><accession>Z</accession><sequence>A</sequence></entry></uniprot>""" % "".join(features)
        with gzip.open(source / "a.xml.gz", "wt", encoding="utf-8") as stream:
            stream.write(body)
        (source / "b.xml").write_text(body.replace("First", "Later"), encoding="utf-8")
        summary = xml.extract([source], source)
        self.assertEqual((summary["total_parsed"], summary["unique_proteins"], summary["valid_proteins"]), (4, 2, 1))
        p, = llm.read_jsonl(source / self.data.name)
        self.assertEqual((p["uid"], p["protein_name"], p["sequence"], p["is_temporal_new"]), ("X", "First", "ACDEF", True))
        self.assertEqual((p["pfam_ids"], p["interpro_ids"]), (["PF2"], ["I1", "I2"]))
        self.assertEqual(p["cc_texts"], {"catalytic activity": ["A = B", "Physiological direction: left-to-right", "Note"]})
        self.assertEqual(len(p["instances"]), 5)
        ft, = [i for i in p["instances"] if i["ligand_part"] == "X"]
        self.assertEqual(ft["spans"], [[0, 2], [4, 5]])
        self.assertEqual(ft["raw_ft_desc"], "A; B")
        self.assertEqual(ft["eco_codes"], ["ECO:0000250", "ECO:0007744"])
        self.assertTrue(ft["is_experimental_gold"])


class DedupC70Tests(Workspace):
    def setUp(self):
        self.out = self.folder / self._testMethodName
        self.out.mkdir()
        self.source = self.out / "input.jsonl"
        self.tsv = self.out / "c70.tsv"
        self.kept = self.out / "proteins_c70_dedup.jsonl.gz"
        self.manifest = self.out / "c70_dedup_manifest.jsonl.gz"
        self.args = ["--instances-jsonl", str(self.source), "--out-dir", str(self.out)]

    @staticmethod
    def protein(uid, sequence, ligand="ATP", gold=False, new=False, cc=None, desc="", ligand_id=""):
        ft = dict(instance_id=uid + "_inst_01", ligand_name=ligand, ligand_id=ligand_id,
                  is_experimental_gold=gold, raw_ft_desc=desc, spans=[[0, 1]])
        return dict(uid=uid, sequence=sequence, is_temporal_new=new, cc_texts=cc or {}, instances=[ft],
                    created="2025-01-01" if new else "2024-12-31")

    def offline(self, rows, groups, temporal_groups=None):
        write_jsonl(self.source, rows)
        keys = {p["uid"]: split.seq_hash(p["sequence"]) for p in rows}

        def memberships(path, clusters):
            path.write_text("".join(f"{keys[group[0]]}\t{keys[uid]}\n"
                                    for group in clusters for uid in group), encoding="ascii")

        memberships(self.tsv, groups)
        args = self.args + ["--precomputed-cluster-tsv", str(self.tsv)]
        if temporal_groups is not None:
            temporal_tsv = self.out / "temporal.tsv"
            memberships(temporal_tsv, temporal_groups)
            args.extend(["--precomputed-temporal-cluster-tsv", str(temporal_tsv)])
        stdout = io.StringIO()
        with patch.object(dedup.subprocess, "run", side_effect=AssertionError("offline only")), \
                redirect_stdout(stdout):
            summary = dedup.main(args)
        self.assertEqual(json.loads(stdout.getvalue()), summary)
        self.assertEqual(json.loads((self.out / "c70_dedup_summary.json").read_text(encoding="utf-8")), summary)
        audit = list(llm.read_jsonl(self.manifest))
        self.assertEqual([r["uid"] for r in audit], [p["uid"] for p in rows])
        for row in audit:
            self.assertEqual(row["seq_hash"], keys[row["uid"]])
        return summary, {p["uid"]: p for p in llm.read_jsonl(self.kept)}, {r["uid"]: r for r in audit}

    def test_c100_quality_temporal_and_ties(self):
        old = self.protein("old", "ACDEF", "GTP", gold=True, cc={"function": ["Longer text"], "domain": ["D"]})
        rich = self.protein("rich", "ACDEF", gold=True, new=True)
        rich["instances"].append(dict(instance_id="rich_inst_02", is_experimental_gold=True, spans=[[2, 3]]))
        a = self.protein("A", "MNPQR", new=True)
        b = self.protein("B", "MNPQR", new=True)
        entries = [old, self.protein("old_copy", "ACDEF"), rich,
                   self.protein("reissue", "ACDEF", new=True), b, a]
        for rows in (entries, entries[::-1]):
            summary, kept, audit = self.offline(rows, [["old"]])
            self.assertEqual(set(kept), {"old", "A"})
            for p, prefix in [(old, "H_"), (a, "T_")]:
                self.assertEqual(kept[p["uid"]], dict(p, c70_keep_reason="primary_rep",
                                                     c70_cluster_id=prefix + split.seq_hash(p["sequence"])))
            for uid in ("rich", "reissue"):
                self.assertEqual(audit[uid]["status"], "dropped_temporal_exact_in_historical")
                self.assertEqual(audit[uid]["representative_uid"], "old")
                self.assertIsNone(audit[uid]["c70_cluster_id"])
            for uid, rep in [("old_copy", "old"), ("B", "A")]:
                self.assertEqual(audit[uid]["status"], "dropped_c100_exact")
                self.assertEqual(audit[uid]["representative_uid"], rep)
                self.assertEqual(audit[uid]["c70_cluster_id"], kept[rep]["c70_cluster_id"])
            self.assertEqual(summary["historical_pool"], dict(
                input_proteins=2, unique_c100_sequences=1, dropped_c100_exact_proteins=1,
                c70_clusters=1, kept_proteins=1, dropped_c70_redundant_proteins=0))
            self.assertEqual(summary["temporal_new_pool"], dict(
                input_proteins=4, dropped_exact_in_historical_proteins=2, unique_novel_c100_sequences=1,
                dropped_c100_exact_proteins=1, c70_clusters=1, kept_proteins=1, dropped_c70_redundant_proteins=0))
            self.assertEqual(summary["dropped_c100_exact_proteins"], 2)
            self.assertEqual(summary["input_experimental_gold_instances"], 3)
            self.assertEqual(summary["kept_experimental_gold_instances"], 1)
            self.assertEqual(summary["kept_temporal_new_proteins"], 1)
            self.assertEqual(summary["kept_by_reason"], dict(primary_rep=2, exempt_experimental_gold=0,
                                                            exempt_functional_divergence=0))
        for pool, seq in [("hist", "ACDEF"), ("temp", "MNPQR")]:
            self.assertEqual((self.out / f"{pool}_unique_c100.fasta").read_bytes(),
                             f">{split.seq_hash(seq)}\n{seq}\n".encode("ascii"))

    def test_quality_key_precedence(self):
        kinds = self.protein("Z", "ACDE", cc={"domain": ["A"], "function": ["B"]})
        count = self.protein("Y", "ACDE", cc={"domain": ["X"]})
        count["instances"].append({"raw_ft_desc": "site"})
        chars = self.protein("X", "ACDE", cc={"domain": ["ABC", "DEF"]})
        tie = self.protein("A", "ACDE", cc={"domain": "ABCDEF"})
        short = self.protein("B", "ACDE", cc={"domain": ["ABCDE"]})
        rows = sorted([short, chars, count, tie, kinds], key=dedup.quality_key)
        self.assertEqual([p["uid"] for p in rows], ["Z", "Y", "A", "X", "B"])

    def test_primary_exemptions_and_manifest(self):
        primary = self.protein("primary", "ACDEFA", gold=True, cc={"function": ["Binds ATP."]})
        primary["instances"][0]["spans"].append([3, 4])
        gold = self.protein("gold", "ACDEFC", gold=True)
        rows = [
            self.protein("redundant", "ACDEFD", " atp "),
            self.protein("same_gtp", "ACDEFE", "gtp"),
            self.protein("same_inactive", "ACDEFF", desc="Pseudokinase"),
            self.protein("gtp", "ACDEFG", "GTP"),
            self.protein("inactive", "ACDEFH", cc={"domain": ["Catalytically inactive kinase."]}),
            self.protein("redundant_copy", "ACDEFD", "UTP"),
            gold, primary,
        ]
        group = [p["uid"] for p in rows if p["uid"] != "redundant_copy"]
        summary, kept, audit = self.offline(rows, [group])
        rep = "H_" + split.seq_hash("ACDEFD")
        reasons = dict(primary="primary_rep", gold="exempt_experimental_gold",
                       gtp="exempt_functional_divergence", inactive="exempt_functional_divergence")
        self.assertEqual(set(kept), set(reasons))
        for p in rows:
            uid = p["uid"]
            self.assertEqual(audit[uid]["c70_cluster_id"], rep)
            self.assertEqual(audit[uid]["keep_reason"], reasons.get(uid))
            if uid in reasons:
                self.assertEqual(kept[uid], dict(p, c70_cluster_id=rep, c70_keep_reason=reasons[uid]))
                self.assertEqual(audit[uid]["status"], "kept")
                self.assertEqual(audit[uid]["representative_uid"], uid)
            elif uid == "redundant_copy":
                self.assertEqual(audit[uid]["status"], "dropped_c100_exact")
                self.assertEqual(audit[uid]["representative_uid"], "redundant")
            else:
                self.assertEqual(audit[uid]["status"], "dropped_c70_redundant")
                self.assertEqual(audit[uid]["representative_uid"], "primary")
        expected = dict(input_proteins=8, input_instances=8, input_experimental_gold_instances=2,
                        unique_c100_sequences=7, dropped_c100_exact_proteins=1, c70_clusters=1,
                        kept_proteins=4, dropped_c70_redundant_proteins=3, kept_instances=4,
                        kept_discontinuous_instances=1, kept_experimental_gold_instances=2,
                        kept_temporal_new_proteins=0, min_seq_id=0.7, coverage=0.8, cov_mode=0,
                        kept_by_reason=dict(primary_rep=1, exempt_experimental_gold=1,
                                            exempt_functional_divergence=2))
        self.assertEqual({k: summary[k] for k in expected}, expected)

    def test_gold_updates_coverage_and_clusters_are_independent(self):
        rows = [
            self.protein("A", "ACDEA", gold=True),
            self.protein("B", "ACDEC", "GTP", gold=True, ligand_id="L1", desc="Pseudokinase"),
            self.protein("C", "ACDED", "alias", ligand_id="L1", cc={"domain": ["Lacks kinase activity"]}),
            self.protein("D", "MNPQA"),
            self.protein("E", "MNPQC", desc="Pseudokinase"),
            self.protein("F", "MNPQD", "   "),
        ]
        _, kept, audit = self.offline(rows, [["C", "B", "A"], ["F", "E", "D"]])
        self.assertEqual(set(kept), {"A", "B", "D", "E"})
        self.assertEqual(kept["B"]["c70_keep_reason"], "exempt_experimental_gold")
        self.assertEqual(kept["E"]["c70_keep_reason"], "exempt_functional_divergence")
        self.assertEqual(audit["C"]["representative_uid"], "A")
        self.assertEqual(audit["F"]["representative_uid"], "D")

    def test_temporal_first_dedup_and_split(self):
        old = self.protein("old", "ACDE")
        new = self.protein("new", "ACDE", gold=True, new=True)
        wet = self.protein("wet", "ACDG", gold=True, new=True)
        future = self.protein("future", "ACDF", "GTP", new=True)
        recent = self.protein("recent", "ACDH", gold=True, new=True)
        redundant = self.protein("redundant", "ACDI", new=True)
        summary, kept, audit = self.offline([new, wet, future, old, recent, redundant], [["old"]],
                                            [["future", "wet", "recent", "redundant"]])
        self.assertEqual(audit["new"]["status"], "dropped_temporal_exact_in_historical")
        self.assertEqual(audit["new"]["representative_uid"], "old")
        self.assertEqual(audit["redundant"]["status"], "dropped_c70_redundant")
        self.assertEqual(summary["temporal_new_pool"]["dropped_c70_redundant_proteins"], 1)
        self.assertEqual(kept["old"]["c70_keep_reason"], "primary_rep")
        self.assertEqual(kept["recent"]["c70_keep_reason"], "primary_rep")
        self.assertEqual(kept["wet"]["c70_keep_reason"], "exempt_experimental_gold")
        self.assertEqual(kept["future"]["c70_keep_reason"], "exempt_functional_divergence")
        out = self.out / "split"

        def invoke(cmd, check):
            self.assertEqual(Path(cmd[4]).name, "train_hits.tsv")
            target = split.seq_hash(old["sequence"])
            Path(cmd[4]).write_text("".join(f"{split.seq_hash(p['sequence'])}\t{target}\t0.75\t1\t1\n"
                                            for p in (wet, future, recent)), encoding="ascii")

        with patch.object(split.subprocess, "run", side_effect=invoke) as run, redirect_stdout(io.StringIO()):
            split.main(["--instances-jsonl", str(self.kept), "--out-dir", str(out)])
        run.assert_called_once()
        rows = {r["uid"]: r for r in llm.read_jsonl(out / "uid_splits.jsonl.gz")}
        self.assertEqual({uid: r["split"] for uid, r in rows.items()},
                         {"old": "train", "wet": "temporal_new", "future": "temporal_new", "recent": "temporal_new"})
        self.assertFalse(rows["old"]["has_experimental_gold"])
        for uid in kept:
            self.assertEqual(rows[uid]["c70_cluster_id"], kept[uid]["c70_cluster_id"])
            self.assertEqual(kept[uid]["is_temporal_new"], uid != "old")
            self.assertEqual(kept[uid]["created"] >= "2025-01-01", uid != "old")
            if uid != "old":
                self.assertEqual(rows[uid]["max_fident_to_train"], 0.75)

    def test_independent_cluster_commands_and_reentry_of_dropped_history(self):
        rows = [self.protein("new", "ACDE", gold=True, new=True), self.protein("old", "ACDE"),
                self.protein("primary", "ACDF", gold=True), self.protein("novel", "ACDG", new=True)]
        write_jsonl(self.source, rows)
        pools = {"hist": ["ACDE", "ACDF"], "temp": ["ACDG"]}

        def invoke(cmd, check):
            pool = Path(cmd[2]).name.split("_")[0]
            keys = sorted(split.seq_hash(seq) for seq in pools[pool])
            self.assertEqual(Path(cmd[2]).read_text(encoding="ascii").splitlines()[::2], [">" + k for k in keys])
            Path(cmd[3] + "_cluster.tsv").write_text("".join(f"{keys[0]}\t{k}\n" for k in keys), encoding="ascii")

        with patch.object(dedup.subprocess, "run", side_effect=invoke) as run, redirect_stdout(io.StringIO()):
            dedup.main(self.args)
        self.assertEqual(run.call_count, 2)
        self.assertEqual({Path(c.args[0][2]).name for c in run.call_args_list},
                         {"hist_unique_c100.fasta", "temp_unique_c100.fasta"})
        self.assertEqual(len({c.args[0][4] for c in run.call_args_list}), 2)
        audit = {r["uid"]: r for r in llm.read_jsonl(self.manifest)}
        self.assertEqual(audit["old"]["status"], "dropped_c70_redundant")
        self.assertEqual(audit["new"]["status"], "dropped_temporal_exact_in_historical")
        self.assertEqual(audit["new"]["representative_uid"], "old")
        self.assertEqual({p["uid"] for p in llm.read_jsonl(self.kept)}, {"primary", "novel"})

    def test_mock_mmseqs_on_extracted_gzip(self):
        keys = [split.seq_hash(p["sequence"]) for p in self.proteins.values()]

        def invoke(cmd, check):
            Path(cmd[3] + "_cluster.tsv").write_text("".join(f"{k}\t{k}\n" for k in keys), encoding="ascii")

        with patch.object(dedup.subprocess, "run", side_effect=invoke) as run, redirect_stdout(io.StringIO()):
            summary = dedup.main(["--instances-jsonl", str(self.data), "--out-dir", str(self.out)])
        run.assert_called_once_with(["mmseqs", "easy-cluster", str(self.out / "hist_unique_c100.fasta"),
                                     str(self.out / "hist_cluster70"), str(self.out / "tmp_hist_c70"),
                                     "--min-seq-id", "0.7", "-c", "0.8", "--cov-mode", "0", "--threads", "8"],
                                    check=True)
        self.assertEqual([summary[k] for k in ("kept_proteins", "kept_instances", "kept_discontinuous_instances",
                                              "kept_experimental_gold_instances")], [7, 66, 16, 31])
        for p in llm.read_jsonl(self.kept):
            self.assertEqual(p, dict(self.proteins[p["uid"]], c70_cluster_id="H_" + split.seq_hash(p["sequence"]),
                                     c70_keep_reason="primary_rep"))

    def test_invalid_memberships_duplicate_uid_and_hash_collision(self):
        rows = [self.protein("A", "ACDE"), self.protein("B", "MNPQ")]
        a, b = [split.seq_hash(p["sequence"]) for p in rows]
        write_jsonl(self.source, rows)
        args = self.args + ["--precomputed-cluster-tsv", str(self.tsv)]
        for data, error in [(f"{a}\t{a}\n", "Missing"), (f"{a}\t{a}\n{b}\t{a}\n", "Conflicting"),
                            (f"{a}\t{b}\n{b}\t{a}\n", "Conflicting"),
                            (f"{a}\tunknown\n", "Unexpected")]:
            self.tsv.write_text(data, encoding="ascii")
            with self.assertRaisesRegex(ValueError, error):
                dedup.main(args)
        with patch.object(dedup, "seq_hash", return_value=a), self.assertRaisesRegex(ValueError, "collision"):
            dedup.main(args)
        write_jsonl(self.source, [rows[0], rows[0]])
        with self.assertRaisesRegex(ValueError, "Duplicate uid"):
            dedup.main(args)

    def test_inconsistent_historical_date_rejected_before_clustering(self):
        late = dict(self.protein("late", "ACDE"), created="2025-01-01")
        with self.assertRaisesRegex(ValueError, "created"):
            self.offline([late], [["late"]])


class SplitTests(Workspace):
    def setUp(self):
        self.out = self.folder / self._testMethodName
        self.out.mkdir()
        self.source = self.out / "data.jsonl"
        self.args = ["--instances-jsonl", str(self.source), "--out-dir", str(self.out)]
        self.rows = []
        # Twenty historical groups per stratum. Only the second member can carry gold.
        for n in range(40):
            group = f"C{n:02d}"
            self.rows.append(dict(uid=group + "A", sequence=group + "A", c70_cluster_id=group,
                                  is_temporal_new=False, created="2024-12-31", interpro_ids=["I"], instances=[{}]))
            self.rows.append(dict(uid=group + "B", sequence=group + "B", c70_cluster_id=group,
                                  is_temporal_new=False, created="2024-12-31", interpro_ids=["I"],
                                  instances=[dict(is_experimental_gold=n >= 20) for _ in range(2)]))
        for n in range(3):
            self.rows.append(dict(uid=f"T{n}", sequence=f"T{n}", c70_cluster_id="recent",
                                  is_temporal_new=True, created="2025-01-01", interpro_ids=["unseen"],
                                  instances=[dict(is_experimental_gold=n == 2)]))
        write_jsonl(self.source, self.rows)

    def run_split(self, *extra):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            summary = split.main(self.args + list(extra))
        self.assertEqual(json.loads(stdout.getvalue()), summary)
        self.assertEqual(json.loads((self.out / "split_summary.json").read_text(encoding="utf-8")), summary)
        rows = list(llm.read_jsonl(self.out / "uid_splits.jsonl.gz"))
        self.assertEqual(len(rows), summary["total_input_proteins"])
        self.assertEqual(len({r["uid"] for r in rows}), len(rows))
        return summary, {r["uid"]: r for r in rows}

    def test_stratified_groups_temporal_and_reproducibility(self):
        with patch.object(split.subprocess, "run", side_effect=AssertionError("offline only")):
            summary, rows = self.run_split("--skip-mmseqs-search")
            write_jsonl(self.source, reversed(self.rows))
            self.assertEqual(self.run_split("--skip-mmseqs-search", "--seed", "42"), (summary, rows))
            _, changed = self.run_split("--skip-mmseqs-search", "--seed", "17")
            self.assertNotEqual(changed, rows)

        self.assertEqual(summary["total_input_proteins"], 83)
        self.assertEqual(summary["dropped_proteins"], 0)
        self.assertEqual(summary["historical_connected_components"], 40)
        self.assertEqual(summary["merged_gt70_bridge_pairs"], 0)
        self.assertIsNone(summary["test_max_fident_to_train"])
        self.assertIsNone(summary["val_max_fident_to_train"])
        self.assertEqual(summary["ratios"], dict(train=0.85, val=0.05, test=0.10))
        self.assertFalse(summary["mmseqs_search_performed"])
        self.assertEqual(set(summary["splits"]), {"train", "val", "test", "temporal_new"})
        self.assertEqual({uid for uid, r in rows.items() if r["split"] == "temporal_new"}, {"T0", "T1", "T2"})
        for start in (0, 20):
            labels = Counter()
            for n in range(start, start + 20):
                group = f"C{n:02d}"
                a, b = rows[group + "A"], rows[group + "B"]
                self.assertEqual(a["split"], b["split"])
                labels[a["split"]] += 1
            self.assertEqual(labels, dict(train=17, val=1, test=2))

        for p in self.rows:
            row = rows[p["uid"]]
            label = row["split"]
            self.assertEqual(label == "temporal_new", p["is_temporal_new"])
            self.assertEqual(label == "temporal_new", p["created"] >= "2025-01-01")
            gold = sum(bool(ft.get("is_experimental_gold")) for ft in p["instances"])
            self.assertEqual(row, dict(uid=p["uid"], seq_hash=split.seq_hash(p["sequence"]),
                                      c70_cluster_id=p["c70_cluster_id"], split=label,
                                      max_fident_to_train=1.0 if label == "train" else None,
                                      homology_tier="train" if label == "train" else None,
                                      has_same_ipr_in_train=label != "temporal_new",
                                      num_instances=len(p["instances"]), num_experimental_gold_instances=gold,
                                      has_experimental_gold=bool(gold)))
        for label, groups, size, instances, gold in [
                ("train", 34, 68, 102, 34), ("val", 2, 4, 6, 2),
                ("test", 4, 8, 12, 4), ("temporal_new", 1, 3, 3, 1)]:
            counts = dict(proteins=size, instances=instances, experimental_gold_instances=gold)
            self.assertEqual(summary["splits"][label], dict(counts, unique_sequences=size, c70_groups=groups))
            if label in ("test", "temporal_new"):
                self.assertEqual(summary[label + "_by_homology_tier"], {"unmeasured": counts})

    def test_mixed_clusters_and_invalid_historical_dates_fail_before_search(self):
        old, recent = self.rows[0], self.rows[-1]
        mixed = dict(recent, c70_cluster_id=old["c70_cluster_id"])
        with patch.object(split.subprocess, "run", side_effect=AssertionError("unexpected search")):
            for rows in ([old, mixed], [mixed, old]):
                write_jsonl(self.source, rows)
                with self.assertRaisesRegex(ValueError, "^Mixed temporal_new state inside c70_cluster_id$"):
                    self.run_split()
            for created in ("2025-01-01", "2026-01-01"):
                write_jsonl(self.source, [dict(old, created=created)])
                with self.assertRaisesRegex(ValueError, "created"):
                    self.run_split("--skip-mmseqs-search")
            _, rows = self.run_split("--skip-mmseqs-search", "--temporal-cutoff", "2026-01-02")
            self.assertEqual(rows[old["uid"]]["split"], "train")

    def test_transitive_bridges_coverage_and_deterministic_components(self):
        hits = [
            ("C00A", "C00A", "1", 1, 1),
            ("C00A", "C00B", "0.9", 1, 1),
            ("C00B", "C01A", "0.85", 0.8, 0.8),
            ("C01A", "C00B", "85", 1, 1),
            ("C01B", "C02A", "70.01", 1, 1),
            ("C02B", "C03A", "0.70", 1, 1),
            ("C03B", "C04A", "0.85", 0.79, 1),
            ("C04B", "C05A", "0.85", 1, 0.79),
        ]

        def invoke(cmd, check):
            lines = []
            if Path(cmd[4]).name == "hist_gt70_hits.tsv":
                lines = [f"{split.seq_hash(a)}\t{split.seq_hash(b)}\t{value}\t{qcov}\t{tcov}\n"
                         for a, b, value, qcov, tcov in hits]
            Path(cmd[4]).write_text("".join(lines), encoding="ascii")

        with patch.object(split.subprocess, "run", side_effect=invoke), \
                patch.object(split, "assign_groups", wraps=split.assign_groups) as assign:
            summary, rows = self.run_split()
            hits.reverse()
            write_jsonl(self.source, reversed(self.rows))
            self.assertEqual(self.run_split(), (summary, rows))
        # Independent components may land in the same split. Check membership before shuffling.
        expected = {f"C{n:02d}": f"C{n:02d}" for n in range(40)}
        expected.update(C01="C00", C02="C00")
        self.assertEqual([call.args[1] for call in assign.call_args_list], [expected, expected])
        self.assertEqual(summary["historical_connected_components"], 38)
        self.assertEqual(summary["merged_gt70_bridge_pairs"], 2)
        self.assertEqual(summary["dropped_proteins"], 0)
        self.assertEqual(len(rows), len(self.rows))
        self.assertEqual(len({rows[f"C0{n}{s}"]["split"] for n in (0, 1, 2) for s in "AB"}), 1)
        self.assertEqual([summary["splits"][s]["proteins"] for s in split.SPLITS], [68, 4, 8, 3])
        self.assertEqual(summary["test_max_fident_to_train"], 0.0)
        self.assertEqual(summary["val_max_fident_to_train"], 0.0)

    def test_identical_hash_joins_historical_clusters_without_search(self):
        self.rows[2]["sequence"] = self.rows[0]["sequence"]
        write_jsonl(self.source, self.rows)
        summary, rows = self.run_split("--skip-mmseqs-search")
        self.assertEqual(summary["historical_connected_components"], 39)
        self.assertEqual(summary["merged_gt70_bridge_pairs"], 0)
        self.assertEqual(len({rows[uid]["split"] for uid in ("C00A", "C00B", "C01A", "C01B")}), 1)

    def test_protein_quotas_with_unequal_components(self):
        # One 21-protein group and 19 singletons, all in the same stratum.
        entries = [dict(self.rows[n], c70_cluster_id="large" if n < 21 else f"small{n}") for n in range(40)]
        write_jsonl(self.source, entries)
        summary, rows = self.run_split("--skip-mmseqs-search")
        self.assertEqual(summary["historical_connected_components"], 20)
        self.assertEqual(Counter(r["split"] for r in rows.values()), dict(train=34, val=2, test=4))
        self.assertTrue(all(rows[p["uid"]]["split"] == "train" for p in entries[:21]))

    def test_mock_search_measures_final_splits(self):
        offline, rows = self.run_split("--skip-mmseqs-search")
        keys = {label: sorted(uid for uid, r in rows.items() if r["split"] == label)
                for label in offline["splits"]}
        train = keys["train"]
        queries = keys["val"] + keys["test"] + keys["temporal_new"]
        hits = [
            (keys["test"], [None, "30", "0.3001", "50", "0.612378", "0.30", "50.01", "0.5"]),
            (keys["temporal_new"], ["0.1", "33.33", "0.85"]),
            (keys["val"], ["0.45", "0.51", "0.05", "70"]),
        ]

        def invoke(cmd, check):
            self.assertTrue(check)
            if Path(cmd[4]).name == "hist_gt70_hits.tsv":
                fasta = str(self.out / "hist_all.fasta")
                self.assertEqual(cmd, ["mmseqs", "easy-search", fasta, fasta, str(self.out / "hist_gt70_hits.tsv"),
                                       str(self.out / "tmp_gt70"), "-s", "7.5", "-e", "1000", "--max-seqs", "5000",
                                       "--min-seq-id", "0.70", "-c", "0.8", "--cov-mode", "0", "--format-output",
                                       "query,target,fident,qcov,tcov", "--threads", "8"])
                self.assertEqual(Path(fasta).read_text(encoding="ascii").splitlines()[::2],
                                 sorted(">" + r["seq_hash"] for r in rows.values() if r["split"] != "temporal_new"))
                Path(cmd[4]).write_text("", encoding="ascii")
                return
            self.assertEqual(cmd, ["mmseqs", "easy-search", str(self.out / "eval_queries.fasta"),
                                   str(self.out / "train.fasta"), str(self.out / "train_hits.tsv"),
                                   str(self.out / "tmp_search"), "-s", "7.5", "-e", "1000", "--max-seqs", "5000",
                                   "-c", "0.8", "--cov-mode", "0", "--format-output", "query,target,fident,qcov,tcov",
                                   "--threads", "8"])
            for path, uids in [(cmd[2], queries), (cmd[3], train)]:
                expected = sorted((rows[uid]["seq_hash"], uid) for uid in uids)
                self.assertEqual(Path(path).read_text(encoding="ascii"),
                                 "".join(f">{key}\n{seq}\n" for key, seq in expected))
            target = rows[train[0]]["seq_hash"]
            lines = [f"{rows[uid]['seq_hash']}\t{target}\t{value}\t0.8\t0.8\n"
                     for uids, values in hits for uid, value in zip(uids, values) if value is not None]
            # The maximum can precede or follow a weaker hit to another training sequence.
            other = rows[train[1]]["seq_hash"]
            lines.insert(0, f"{rows[keys['test'][4]]['seq_hash']}\t{other}\t0.2\t1\t1\n")
            lines.append(f"{rows[keys['test'][6]]['seq_hash']}\t{other}\t0.2\t1\t1\n")
            lines.append(f"{rows[keys['test'][0]]['seq_hash']}\t{other}\t0.99\t0.79\t1\n")
            lines.append(f"{rows[keys['val'][0]]['seq_hash']}\t{other}\t0.99\t1\t0.79\n")
            Path(cmd[4]).write_text("".join(lines), encoding="ascii")

        with patch.object(split.subprocess, "run", side_effect=invoke) as run:
            summary, measured = self.run_split()
        self.assertEqual(run.call_count, 2)
        self.assertTrue(summary["mmseqs_search_performed"])
        self.assertEqual(summary["test_max_fident_to_train"], 0.612378)
        self.assertEqual(summary["val_max_fident_to_train"], 0.70)
        self.assertEqual(summary["splits"], offline["splits"])
        self.assertEqual({u: r["split"] for u, r in measured.items()}, {u: r["split"] for u, r in rows.items()})
        self.assertTrue(all(measured[uid] == rows[uid] for uid in train))
        low, mid, high = "low_le30", "mid_30_50", "high_gt50"
        for label, expected in [
                ("test", [(0.0, low), (0.3, low), (0.3001, mid), (0.5, mid),
                          (0.612378, high), (0.3, low), (0.5001, high), (0.5, mid)]),
                ("temporal_new", [(0.1, low), (0.3333, mid), (0.85, high)]),
                ("val", [(0.45, mid), (0.51, high), (0.05, low), (0.7, high)])]:
            self.assertEqual([(measured[u]["max_fident_to_train"], measured[u]["homology_tier"])
                              for u in keys[label]], expected)
        self.assertEqual(summary["test_by_homology_tier"], {
            low: dict(proteins=3, instances=5, experimental_gold_instances=2),
            mid: dict(proteins=3, instances=5, experimental_gold_instances=2),
            high: dict(proteins=2, instances=2, experimental_gold_instances=0),
        })
        self.assertEqual(summary["temporal_new_by_homology_tier"], {
            low: dict(proteins=1, instances=1, experimental_gold_instances=0),
            mid: dict(proteins=1, instances=1, experimental_gold_instances=0),
            high: dict(proteins=1, instances=1, experimental_gold_instances=1),
        })

    def test_eval_guard_rejects_both_historical_splits_before_writing(self):
        # With only one historical evaluation split, every query is from that split.
        write_jsonl(self.source, self.rows[:-3])

        def invoke(cmd, check):
            line = ""
            if Path(cmd[4]).name == "train_hits.tsv":
                query, target = [Path(path).read_text(encoding="ascii").splitlines()[0][1:] for path in cmd[2:4]]
                line = f"{query}\t{target}\t{identity}\t0.8\t0.8\n"
            Path(cmd[4]).write_text(line, encoding="ascii")

        for label in ("val", "test"):
            for identity in ("0.7001", "0.70001", "70.01"):
                with self.subTest(label=label, identity=identity), patch.object(split.subprocess, "run", side_effect=invoke):
                    with self.assertRaisesRegex(ValueError, label + " .*max_fident_to_train"):
                        self.run_split("--train-ratio", "0.9", "--val-ratio", "0.1" if label == "val" else "0",
                                       "--test-ratio", "0.1" if label == "test" else "0")
                    self.assertFalse((self.out / "uid_splits.jsonl.gz").exists())
                    self.assertFalse((self.out / "split_summary.json").exists())

    def test_hash_fallback_and_unique_search_sequences(self):
        old = dict(uid="old", sequence="ACDE", instances=[{}], is_temporal_new=False)
        recent = dict(old, uid="recent", sequence="ACDF", is_temporal_new=True)
        write_jsonl(self.source, [dict(old, uid="old2"), old, recent, dict(recent, uid="copy")])
        with patch.object(split.subprocess, "run") as run:
            (self.out / "train_hits.tsv").write_text("", encoding="ascii")
            summary, rows = self.run_split("--mmseqs-bin", "custom", "--threads", "2")
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0][0], "custom")
        self.assertEqual(run.call_args.args[0][-2:], ["--threads", "2"])
        for label, name, pair in [("train", "train", ("old", "old2")),
                                  ("temporal_new", "eval_queries", ("recent", "copy"))]:
            self.assertEqual(summary["splits"][label], dict(proteins=2, unique_sequences=1, c70_groups=1,
                                                           instances=2, experimental_gold_instances=0))
            self.assertEqual((self.out / (name + ".fasta")).read_text(encoding="ascii").count(">"), 1)
            for uid in pair:
                self.assertEqual(rows[uid]["split"], label)
                self.assertEqual(rows[uid]["c70_cluster_id"], rows[uid]["seq_hash"])
                self.assertEqual(rows[uid]["max_fident_to_train"], 1.0 if label == "train" else 0.0)

    def test_rounding_and_missing_search_side(self):
        # Each stratum has 20 proteins. No intact pair improves on a quota of one.
        write_jsonl(self.source, self.rows[:20] + self.rows[40:60])
        with patch.object(split.subprocess, "run") as run:
            summary, _ = self.run_split("--skip-mmseqs-search")
            run.assert_not_called()
            self.assertEqual(summary["splits"]["val"]["c70_groups"], 0)
            self.assertEqual(summary["splits"]["test"]["c70_groups"], 2)
            (self.out / "hist_gt70_hits.tsv").write_text("", encoding="ascii")
            for train, test, label in [("1", "0", "train"), ("0", "1", "test")]:
                summary, rows = self.run_split("--train-ratio", train, "--val-ratio", "0", "--test-ratio", test)
                run.assert_called_once()
                self.assertEqual(Path(run.call_args.args[0][4]).name, "hist_gt70_hits.tsv")
                run.reset_mock()
                self.assertFalse(summary["mmseqs_search_performed"])
                self.assertEqual({r["split"] for r in rows.values()}, {label})
                if label == "test":
                    self.assertTrue(all(r["max_fident_to_train"] is None and r["homology_tier"] is None
                                        for r in rows.values()))
                    self.assertEqual(summary["test_by_homology_tier"]["unmeasured"]["proteins"], 40)

    def test_invalid_ratios_and_threads(self):
        for extra in [("--train-ratio", "0.849998"), ("--test-ratio", "0.100002"),
                      ("--val-ratio", "-0.05", "--train-ratio", "0.95"),
                      ("--test-ratio", "nan"), ("--threads", "0")]:
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                split.main(self.args + ["--skip-mmseqs-search", *extra])
            self.assertEqual(exc.exception.code, 2)


class RewriteTests(Workspace):
    def setUp(self):
        self.p, self.good = kinase_case(self.proteins)
        self.smb = subset(self.proteins["O14638"], "SMB 1", "SMB 2")

    def check_failure(self, p, rows, n, fragment):
        passed, errors, checks = llm.validate_rewrite_output(p, {"instances": rows})
        self.assertFalse(passed)
        self.assertIn(fragment, " ".join(errors))
        self.assertTrue(any(not flags[llm.CHECKS[n-1]] for flags in checks.values()))

    def test_real_valid_cases(self):
        switch = subset(self.proteins["P08253"], "Cysteine switch")
        row = keep(switch["instances"][0],
                   "The conserved cysteine binds the catalytic zinc ion and inhibits the enzyme.",
                   "Which motif binds the catalytic zinc ion to inhibit the enzyme?",
                   "The conserved cysteine present in the cysteine-switch motif binds the catalytic zinc ion")
        ca_ft = next(i for i in self.proteins["O14638"]["instances"] if i["ligand_name"] == "Ca(2+)")
        ca_only = dict(self.proteins["O14638"], instances=[ca_ft])
        ca_row = dict(keep(ca_ft, "This binding site coordinates a calcium ion (Ca(2+)).",
                           "Which binding site coordinates the calcium ion?"),
                      source_basis="FT_ONLY", evidence_quote="Ca(2+) CHEBI:29108")
        for p, rows in [(self.p, [self.good]), (switch, [row]), (ca_only, [ca_row]),
                        (self.smb, list(map(insufficient, self.smb["instances"])))]:
            valid, errors, checks = llm.validate_rewrite_output(p, {"instances": rows})
            self.assertTrue(valid, errors)
            self.assertTrue(all(all(c.values()) and len(c) == 5 for c in checks.values()))

    def test_schema(self):
        self.check_failure(self.p, [], 1, "missing instance_id")
        self.check_failure(self.p, [self.good, self.good], 1, "duplicate")
        self.check_failure(self.p, [dict(self.good, instance_id="wrong")], 1, "Unknown")
        self.check_failure(self.p, [dict(self.good, grounding_query="Where?")], 1, "5-65")
        self.check_failure(self.p, [dict(self.good, referring_description="word " * 111)], 1, "6-110")
        self.check_failure(self.p, [dict(self.good, status=[])], 1, "strings")
        for bad in [None, [], {"instances": [42]}, {"instances": "no"}]:
            self.assertFalse(llm.validate_rewrite_output(self.p, bad)[0])

    def test_quotes_and_bare_labels(self):
        self.check_failure(self.p, [dict(self.good, evidence_quote="Unrelated text invented by the model.")],
                           2, "evidence_quote not found verbatim in protein CC")
        self.check_failure(self.p, [dict(self.good, evidence_quote="inactive")], 2, "not found")
        a, b = self.smb["instances"]
        forced = keep(a, "This SMB domain mediates an invented binding interaction.",
                      "Which region mediates the proposed binding interaction?")
        self.check_failure(self.smb, [forced, insufficient(b)], 2, "Bare short FT label 'SMB 1'")
        self.check_failure(self.smb, [dict(forced, grounding_query="Locate the SMB 1 domain."), insufficient(b)],
                           5, "acronym")
        quote = "THE protein  kinase\n domain ... catalytically inactive."
        self.assertTrue(llm.validate_rewrite_output(self.p, {"instances": [dict(self.good, evidence_quote=quote)]})[0])
        self.assertEqual(llm.norm_text("“ABC”\nCys–switch"), '"abc" cys-switch')
        self.assertFalse(llm.verbatim("The protein kinase ... fake", llm.norm_text(llm.cc_text(self.p))))

    def test_hollow_templates(self):
        for desc in ["This kinase plays a key role in this protein function.",
                     "This is a protein kinase domain present in this protein."]:
            self.check_failure(self.p, [dict(self.good, referring_description=desc)], 3, "hollow")

    def test_ligand_polarity_and_diversity(self):
        self.check_failure(self.p, [dict(self.good, referring_description="This domain catalyzes phosphate transfer to proteins.")],
                           4, "polarity")
        p = self.proteins["P11473"]
        zinc = next(i for i in p["instances"] if i["ligand_name"] == "Zn(2+)")
        row = keep(zinc, "This pocket binds the first zinc ion in this protein.",
                   "Which binding pocket coordinates the first zinc ion?")
        self.assertTrue(llm.validate_rewrite_output(dict(p, instances=[zinc]), {"instances": [row]})[0])
        self.check_failure(dict(p, instances=[zinc]), [dict(row, referring_description="This pocket binds an unspecified metal ion.")],
                           4, "missing ligand")
        self.assertFalse(llm.mentions_ligand("Ca(2+)", "catalytic pocket"))
        self.assertTrue(llm.mentions_ligand("ATP", "binds adenosine triphosphate"))
        other = dict(zinc, ft_type="active site", instance_id="another")
        self.check_failure(dict(p, instances=[zinc, other]), [row, dict(row, instance_id="another")],
                           4, "near-duplicate")
        other["ft_type"] = "repeat"
        self.assertTrue(llm.validate_rewrite_output(dict(p, instances=[zinc, other]),
                        {"instances": [row, dict(row, instance_id="another")]})[0])

    def test_leakage(self):
        for leak in ["residues 69-379", "69..379", "IPR000719", "PF00069", "position 379", "aa 69"]:
            self.check_failure(self.p, [dict(self.good, grounding_query=f"Which region includes the annotation {leak}?")],
                               5, "leaks")

    def test_retry_with_feedback(self):
        mock = Mock(side_effect=[json.dumps({"instances": []}), json.dumps({"instances": [self.good]})])
        result = llm.rewrite_protein(self.p, mock)
        self.assertTrue(result["validation_passed"])
        self.assertEqual(result["retry_count"], 1)
        self.assertEqual(mock.call_count, 2)
        messages = mock.call_args.args[0]
        self.assertIn("missing instance_id", messages[-1]["content"])
        self.assertEqual(messages[-2]["role"], "assistant")
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["[THIS PROTEIN'S CC]"], self.p["cc_texts"])
        self.assertEqual(payload["[RAW FT]"][0]["instance_id"], self.good["instance_id"])

    def test_partial_rejection_and_malformed_json(self):
        second = dict(self.p["instances"][0], instance_id="second", raw_ft_desc="SMB 2")
        p = dict(self.p, instances=self.p["instances"] + [second])
        mock = Mock(return_value=json.dumps({"instances": [self.good, dict(self.good, instance_id="second",
                                                                            source_basis="FT_ONLY", evidence_quote="")]}))
        result = llm.rewrite_protein(p, mock)
        self.assertEqual(mock.call_count, 3)
        self.assertFalse(result["validation_passed"])
        self.assertEqual([i["status"] for i in result["instances"]], ["KEEP", "VALIDATION_REJECTED"])
        self.assertIn("second", result["validation_errors"][0])
        bad = llm.rewrite_protein(self.p, Mock(return_value="not json"), 0)
        self.assertEqual(bad["instances"][0]["status"], "VALIDATION_REJECTED")

    def test_giant_protein_subbatching(self):
        base_ft = self.smb["instances"][0]
        feats = [dict(base_ft, instance_id=f"G_inst_{i:03d}") for i in range(70)]
        giant = dict(self.smb, uid="GIANT", instances=feats)
        mock = Mock(side_effect=self.mock_completion)
        res = llm.rewrite_protein(giant, mock, max_batch_instances=30)
        self.assertEqual(mock.call_count, 3)
        self.assertTrue(res["validation_passed"])
        self.assertEqual([i["instance_id"] for i in res["instances"]], [f["instance_id"] for f in feats])
        self.assertEqual(len(res["per_instance_checks"]), 70)

    def test_shard_and_resume_after_interruption(self):
        out = self.folder / "shard.jsonl"
        mock = Mock(side_effect=self.mock_completion)
        llm.run_rewrite(self.data, out, mock, shard_size=2, shard_index=1)
        self.assertEqual(mock.call_count, 2)
        with out.open("ab") as stream:
            stream.write(b'{"uid":"incomplete')
        llm.run_rewrite(self.data, out, mock, shard_size=2, shard_index=1)
        self.assertEqual(mock.call_count, 2)
        self.assertEqual({r["uid"] for r in llm.read_jsonl(out)}, set(list(self.proteins)[2:4]))
        out.write_bytes(out.read_bytes().rstrip())
        llm.run_rewrite(self.data, out, mock, shard_size=2, shard_index=2)
        self.assertEqual(len(list(llm.read_jsonl(out))), 4)

        def disrupted(messages):
            if json.loads(messages[1]["content"])["metadata"]["uid"] == "O00093":
                raise OSError("mock interruption")
            return self.mock_completion(messages)

        with self.assertRaises(llm.RewriteError):
            llm.run_rewrite(self.data, out, disrupted, workers=2, shard_size=2)
        self.assertEqual(len(list(llm.read_jsonl(out))), 5)
        mock.reset_mock()
        llm.run_rewrite(self.data, out, mock, shard_size=2)
        self.assertEqual(mock.call_count, 1)
        self.assertEqual(len(list(llm.read_jsonl(out))), 6)

    @staticmethod
    def mock_completion(messages):
        payload = json.loads(messages[1]["content"])
        return json.dumps({"instances": [insufficient(ft) for ft in payload["[RAW FT]"]]})

    def test_pilot_end_to_end(self):
        pilot, output, report = [self.folder / name for name in ("pilot_input_proteins.jsonl",
                                 "pilot_rewritten.jsonl", "llm_rewrite_pilot_samples.md")]
        llm.main(["select-pilot", "--input-jsonl", str(self.data), "--output-jsonl", str(pilot)])
        selected = list(llm.read_jsonl(pilot))
        self.assertEqual({p["uid"] for p in selected}, set(LENGTHS))
        self.assertEqual({p["pilot_scenario"] for p in selected}, set(llm.SCENARIOS))
        with patch.object(llm, "config", return_value=("fake", "offline", "mock")), \
                patch.object(llm.LLMClient, "__call__", side_effect=self.mock_completion):
            llm.main(["run-rewrite", "--input-jsonl", str(pilot), "--output-jsonl", str(output)])
        self.assertEqual(len(list(llm.read_jsonl(output))), 7)
        with patch.object(llm.os, "environ", {}):
            llm.main(["render-pilot-report", "--input-jsonl", str(pilot),
                      "--rewritten-jsonl", str(output), "--output-md", str(report)])
        data = report.read_text(encoding="utf-8")
        for label in (*llm.SCENARIOS, *llm.CHECKS, "7/7 (100.0%)", "66/66 (100.0%)",
                      "referring_description", "grounding_query", "SMB 1", "INSUFFICIENT_EVIDENCE"):
            self.assertIn(label, data)

    def test_full_pilot_size_and_scenarios(self):
        inputs, output = self.folder / "candidates.jsonl", self.folder / "selected.jsonl"
        candidates = list(self.proteins.values())
        for n in range(10):
            for uid in ("Q7RTN6", "O00093", "P08253", "Q08209", "O14638"):
                p = self.proteins[uid]
                if uid == "O14638":
                    p = subset(p, "SMB 1")
                if uid == "Q08209":
                    p = subset(p, "Interaction with PxIxIF motif in substrate")
                candidates.append(dict(p, uid=f"{uid}_{n}"))
        for name in ("Protein kinase", "Caspase"):
            candidates.append(dict(self.p, uid=name, instances=[dict(self.p["instances"][0], raw_ft_desc=name)],
                                   interpro_ids=[], pfam_ids=[], cc_texts={"catalytic activity": ["A = B"]}))
        write_jsonl(inputs, candidates)
        rows = llm.select_pilot(inputs, output)
        self.assertEqual(rows, llm.select_pilot(inputs, output))
        self.assertEqual(len(rows), len({p["uid"] for p in rows}))
        self.assertTrue(36 <= len(rows) <= 45)
        counts = Counter(p["pilot_scenario"] for p in rows)
        for key, lower, upper in zip(llm.SCENARIOS, (7, 8, 8, 6, 7), llm.MAXIMA):
            self.assertTrue(lower <= counts[key] <= upper, counts)
        self.assertTrue({"Q7RTN6", "O15519", "Protein kinase", "Caspase"}.issubset(
            {p["uid"] for p in rows if p["pilot_scenario"] == llm.SCENARIOS[0]}))

    def test_config_and_transport_without_network(self):
        dummy = "unit-test-placeholder"
        settings = 'export LLM_API_KEY="' + dummy + '"\nLLM_BASE_URL="https://offline.invalid/v1/"\n'
        with patch.object(Path, "open", mock_open(read_data=settings)), patch.object(llm.os, "environ", {}):
            client = llm.LLMClient(*llm.config("virtual", "chosen"))
        self.assertEqual(client.url, "https://offline.invalid/v1/chat/completions")
        self.assertEqual(client.model, "chosen")
        def response(content):
            stream = io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())
            return stream

        with patch.object(llm.urllib.request, "build_opener") as opener, patch.object(llm.time, "sleep") as sleep:
            opener.return_value.open.side_effect = [
                llm.urllib.error.HTTPError(client.url, 429, dummy, {}, io.BytesIO()),
                llm.urllib.error.HTTPError(client.url, 503, dummy, {}, io.BytesIO()),
                OSError(dummy), response("{}"), response(dummy)]
            self.assertEqual(client([]), "{}")
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2, 4])
            with self.assertRaises(llm.RewriteError) as exc:
                client([])
            self.assertNotIn(dummy, str(exc.exception))


class AssembleTasksTests(Workspace):
    def setUp(self):
        self.root = self.folder / self._testMethodName
        self.shards = self.root / "shards"
        self.shards.mkdir(parents=True)
        self.out = self.root / "out"
        self.inputs = self.root / "proteins.jsonl"
        self.splits = self.root / "splits.jsonl"
        self.args = ["--proteins-jsonl", str(self.inputs), "--splits-jsonl", str(self.splits),
                     "--rewritten-dir", str(self.shards), "--out-dir", str(self.out)]

    @staticmethod
    def ft(iid, spans=None, raw="", name="", ligand="", kind="binding site"):
        return dict(instance_id=iid, ft_type=kind, spans=spans if spans is not None else [[2, 3]],
                    raw_ft_desc=raw, ligand_name=name, ligand_id=ligand, ligand_label="", ligand_part="",
                    eco_codes=["ECO:0000269"], is_experimental_gold=True)

    @staticmethod
    def protein(uid, instances, family="1", cc=None, name="Test protein", temporal=False):
        return dict(uid=uid, sequence="A" * 50, length=50, entry_name=uid, protein_name=name,
                    organism="Test", created="2021-01-01", is_temporal_new=temporal,
                    c70_cluster_id=uid, c70_keep_reason="primary_rep", cc_texts=cc or {},
                    interpro_ids=["IPR" + family], pfam_ids=["PF" + family], instances=instances)

    @staticmethod
    def assignment(uid, split="train"):
        return dict(uid=uid, split=split, homology_tier="train" if split == "train" else "low_le30",
                    max_fident_to_train=1.0 if split == "train" else 0.22, has_same_ipr_in_train=True)

    def prepare(self, proteins, splits, rewrites):
        write_jsonl(self.inputs, proteins)
        write_jsonl(self.splits, splits)
        write_jsonl(self.shards / "shard_000.jsonl", rewrites)

    def run_assembly(self, *args):
        with redirect_stdout(io.StringIO()):
            return assemble.main(self.args + list(args))

    def rows(self, task, split="train"):
        return list(llm.read_jsonl(self.out / task / (split + ".jsonl.gz")))

    def test_join_order_grouping_unseen_ligands_ignore_union_and_zero_keep(self):
        seen = self.ft("train_a", name="ATP", ligand="A")
        unseen = self.ft("train_b", name="FAD", ligand="B")
        a = self.ft("left", [[0, 1], [3, 5]], name="ATP", ligand="A")
        b = self.ft("right", [[30, 34]], name="FAD", ligand="B")
        c = self.ft("center", [[20, 23]])
        x = self.ft("ignored", [[5, 10], [17, 19]])
        y = self.ft("rejected", [[6, 13], [15, 17]])
        z = self.ft("zero")
        proteins = [self.protein("Z", [z]), self.protein("T", [unseen, seen]),
                    self.protein("A", [y, c, b, x, a])]
        splits = [self.assignment("T"), self.assignment("Z", "val"), self.assignment("A", "test")]
        query = "Which pocket binds the substrate?"
        rewrites = [dict(uid="T", instances=[keep(seen, "Binds ATP.", query), insufficient(unseen)]),
                    dict(uid="Z", instances=[insufficient(z)]),
                    dict(uid="A", instances=[keep(b, "Binds FAD.", " WHICH  POCKET BINDS THE SUBSTRATE? "),
                                             insufficient(x), keep(a, "Binds ATP.", query, "Coordinates ATP."),
                                             keep(c, "Other.", "Which region recruits calmodulin?"),
                                             dict(insufficient(y), status="VALIDATION_REJECTED")])]
        self.prepare(proteins, splits, rewrites[:2])
        with gzip.open(self.shards / "shard_000.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write(json.dumps(rewrites[2]) + "\n")
        write_jsonl(self.shards / "shard_001.jsonl", rewrites[:2])
        for other in ("anything.jsonl", "shard_001.jsonl.bak", "shard_000.done"):
            (self.shards / other).write_text("not JSON", encoding="utf-8")
        result = self.run_assembly("--grounding-neg-ratio", "0")
        self.assertEqual(result, json.loads((self.out / "assembly_summary.json").read_text(encoding="utf-8")))
        self.assertEqual(result["isoform_qc_filtered"], dict(total=0, by_status={}, by_split={}, manifest_path=None))
        self.assertFalse((self.out / "isoform_filtered_instances.jsonl").exists())
        self.assertIsNone(result["chebi_obo_version"])
        self.assertEqual(result["multi_target_grounding_positives"], 1)
        self.assertEqual(result["task_counts"], dict(referring=4, discovery=2, grounding=3))
        self.assertEqual(result["excluded_zero_keep_proteins_by_split"]["val"], 1)
        seq = list(llm.read_jsonl(self.out / "sequences.jsonl.gz"))
        self.assertEqual([p["uid"] for p in seq], ["A", "T", "Z"])
        self.assertEqual([seq[0][k] for k in ("num_keep_instances", "num_insufficient_instances",
                                              "num_rejected_instances")], [3, 1, 1])
        self.assertEqual(seq[0]["sequence"], "A" * 50)
        self.assertEqual(self.rows("discovery", "val"), [])
        refs = self.rows("referring", "test")
        self.assertEqual([r["sample_id"] for r in refs], ["ref_left", "ref_center", "ref_right"])
        self.assertEqual([r["unseen_ligand_in_train"] for r in refs], [False, False, True])
        self.assertEqual((refs[0]["residue_count"], refs[0]["source_basis"]), (3, "FT_PLUS_CC"))
        g, other = self.rows("grounding", "test")
        self.assertEqual((g["grounding_query"], g["num_targets"]), (query, 2))
        self.assertEqual([t["instance_id"] for t in g["target_instances"]], ["left", "right"])
        self.assertTrue(g["has_discontinuous_target"] and g["has_experimental_gold_target"])
        self.assertTrue(g["unseen_ligand_in_train"])
        self.assertFalse(other["unseen_ligand_in_train"])
        self.assertNotIn("referring_description", g["target_instances"][0])
        discovery, = self.rows("discovery", "test")
        self.assertEqual([t["instance_id"] for t in discovery["target_instances"]], ["left", "center", "right"])
        self.assertEqual([t["instance_id"] for t in discovery["ignore_instances"]], ["ignored", "rejected"])
        self.assertEqual(discovery["ignore_spans"], [[5, 13], [15, 19]])
        for row in refs + [g, other, discovery]:
            self.assertNotIn("sequence", row)
            self.assertEqual((row["length"], row["max_fident_to_train"]), (50, 0.22))

    def test_isoform_manifest_filters_tasks_indexes_and_train_ligands(self):
        good = self.ft("good", [[1, 2]], kind="site")
        mixed = self.ft("mixed", [[3, 4], [9, 10]], "Inactive kinase", "ATP", "CHEBI:30616")
        bad = self.ft("bad", [[12, 17]], "RNA recognition", "zinc", "Z", "active site")
        ignored = self.ft("ignored", [[16, 20]])
        only = self.ft("only", name="ATP", ligand="CHEBI:30616")
        test = self.ft("test", name="ATP", ligand="CHEBI:30616")
        atp_query = "Which pocket binds ATP?"
        query = "Where is the chromatin remodeling interface?"
        proteins = [self.protein("Z", [only]), self.protein("A", [mixed, good, bad, ignored]),
                    self.protein("B", [test])]
        splits = [self.assignment("Z"), self.assignment("A"), self.assignment("B", "test")]
        rewrites = [dict(uid="Z", instances=[keep(only, "Binds ATP.", atp_query)]),
                    dict(uid="A", instances=[keep(good, "Recruits chromatin.", query),
                                             keep(mixed, "Binds ATP.", atp_query), insufficient(bad),
                                             dict(insufficient(ignored), status="VALIDATION_REJECTED")]),
                    dict(uid="B", instances=[keep(test, "Binds ATP.", atp_query)])]
        self.prepare(proteins, splits, rewrites)
        manifest = self.root / "manifest.jsonl"
        write_jsonl(manifest, [dict(instance_id="only"), dict(instance_id="mixed", uid="A",
                               location_sequences=["A-2"], mixed_with_canonical=True), dict(instance_id="bad")])
        with patch.object(assemble, "negative_pairs", wraps=assemble.negative_pairs) as sample:
            summary = self.run_assembly("--isoform-manifest", str(manifest), "--hard-neg-fraction", "1")
        train, donors = sample.call_args_list[0].args[:2]
        self.assertEqual([d.ids for d in donors], [("good",)])
        self.assertEqual(train["A"].queries, {llm.norm_text(query)})
        self.assertEqual(train["Z"].queries, set())
        for target in train.values():
            self.assertFalse(target.ligand_ids or target.has_ligand or target.has_site or target.negated)
            self.assertFalse(target.specificity)
            self.assertNotIn("inactive kinase", target.raw)
            self.assertEqual(target.text, "test protein")
        self.assertEqual(summary["isoform_qc_filtered"], dict(
            total=3, by_status={"KEEP": 2, "INSUFFICIENT_EVIDENCE": 1}, by_split={"train": 3},
            manifest_path=str(manifest)))
        self.assertEqual(summary["total_instances"], 3)
        self.assertEqual(summary["status_counts"], dict(KEEP=2, INSUFFICIENT_EVIDENCE=0, VALIDATION_REJECTED=1))
        self.assertEqual(summary["excluded_zero_keep_proteins_by_split"]["train"], 1)
        removed = list(llm.read_jsonl(self.out / "isoform_filtered_instances.jsonl"))
        self.assertEqual([(r["uid"], r["instance_id"]) for r in removed], [("A", "bad"), ("A", "mixed"), ("Z", "only")])
        self.assertEqual(removed[1], dict(uid="A", split="train", instance_id="mixed", status="KEEP",
                                          ft_type="binding site", spans=mixed["spans"], location_sequences=["A-2"]))
        self.assertEqual(removed[0]["status"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(removed[2]["location_sequences"], [])
        seq = {r["uid"]: r for r in llm.read_jsonl(self.out / "sequences.jsonl.gz")}
        self.assertEqual(seq["Z"]["num_keep_instances"], 0)
        self.assertEqual((seq["A"]["num_keep_instances"], seq["A"]["num_insufficient_instances"]), (1, 0))
        self.assertEqual([r["instance_id"] for r in self.rows("referring")], ["good"])
        discovery, = self.rows("discovery")
        self.assertEqual(discovery["uid"], "A")
        self.assertEqual([r["instance_id"] for r in discovery["target_instances"]], ["good"])
        self.assertEqual([r["instance_id"] for r in discovery["ignore_instances"]], ["ignored"])
        self.assertEqual(discovery["ignore_spans"], [[16, 20]])
        positive, negative = self.rows("grounding")
        self.assertEqual([r["instance_id"] for r in positive["target_instances"]], ["good"])
        self.assertEqual((negative["uid"], negative["donor_instance_ids"]), ("Z", ["good"]))
        for task in ("referring", "grounding"):
            self.assertTrue(self.rows(task, "test")[0]["unseen_ligand_in_train"])

    def test_isoform_manifest_after_alignment_and_empty_report(self):
        ft = self.ft("aligned")
        manifest = self.root / "manifest.jsonl"
        write_jsonl(manifest, [dict(instance_id="aligned")])
        p, s = self.protein("A", [ft]), self.assignment("A")
        self.prepare([p], [s], [dict(uid="A", instances=[])])
        with self.assertRaisesRegex(ValueError, "instance_id mismatch"):
            self.run_assembly("--isoform-manifest", str(manifest))
        self.prepare([p], [s], [dict(uid="A", instances=[insufficient(ft)])])
        write_jsonl(manifest, [dict(instance_id="unmatched")])
        summary = self.run_assembly("--isoform-manifest", str(manifest))
        self.assertEqual(summary["isoform_qc_filtered"]["total"], 0)
        self.assertEqual((self.out / "isoform_filtered_instances.jsonl").read_bytes(), b"")
        self.assertEqual(summary["total_instances"], 1)
        write_jsonl(manifest, [dict(uid="A")])
        with self.assertRaisesRegex(ValueError, "missing instance_id"):
            self.run_assembly("--isoform-manifest", str(manifest))

    def test_structured_grounding_merges_targets_and_indexes_all_queries(self):
        uid = "A0A098D8A0"
        raw = "For beta-ketoacyl synthase activity"
        queries = ["Which additional residue contributes to beta-ketoacyl synthase activity?",
                   "Which residue catalyzes the beta-ketoacyl synthase reaction?",
                   "Which site supports beta-ketoacyl synthase activity?"]
        features = [self.ft("a", [[2, 3]], raw, kind="active site"),
                    self.ft("b", [[7, 8]], " FOR  beta-ketoacyl synthase activity ", kind="active site"),
                    self.ft("c", [[14, 15], [20, 21]], raw, kind="active site")]
        labels = [keep(ft, raw, q) for ft, q in zip(features, queries)]
        self.prepare([self.protein(uid, features[::-1])], [self.assignment(uid)],
                     [dict(uid=uid, instances=labels[::-1])])
        with patch.object(assemble, "negative_pairs", wraps=assemble.negative_pairs) as sample:
            summary = self.run_assembly()
        self.assertEqual(summary["multi_target_grounding_positives"], 1)
        self.assertEqual(summary["splits"]["train"]["grounding_positive"], 1)
        self.assertEqual(len(self.rows("referring")), 3)
        self.assertEqual(self.rows("discovery")[0]["num_targets"], 3)
        g, = self.rows("grounding")
        self.assertEqual((g["is_positive"], g["num_targets"], g["grounding_query"]), (True, 3, queries[1]))
        self.assertEqual([ft["instance_id"] for ft in g["target_instances"]], ["a", "b", "c"])
        self.assertTrue(g["has_discontinuous_target"] and g["has_experimental_gold_target"])
        self.assertFalse(g["unseen_ligand_in_train"])
        pool, donors = sample.call_args_list[0].args[:2]
        self.assertEqual(pool[uid].queries, set(map(llm.norm_text, queries)))
        d, = donors
        self.assertEqual((d.query, d.normalized, d.ids), (queries[1], llm.norm_text(queries[1]), ("a", "b", "c")))
        for q in queries:
            other = self.donor(q, "Other description.", self.ft("other", raw="Different", kind="site"))
            self.assertTrue(assemble.compatible(other, self.target()))
            self.assertFalse(assemble.compatible(other, pool[uid]))

    @staticmethod
    def grouped_ids(*instances):
        by_query = {}
        for ft in sorted(instances, key=assemble.position):
            by_query.setdefault(llm.norm_text(ft["grounding_query"]), []).append(ft)
        return [[ft["instance_id"] for ft in group] for group in assemble.grounding_groups(by_query)]

    def test_structured_grounding_key_and_nonempty_guard(self):
        a = dict(self.ft("A", [[1, 2]], "Specific role", "ATP", "A"), ligand_label="X", ligand_part="Group",
                 grounding_query="Where does ATP bind?")
        b = dict(a, instance_id="B", spans=[[3, 4]], ligand_name=" atp ", ligand_label="x", ligand_part="group",
                 grounding_query="Which pocket binds ATP?")
        self.assertEqual(self.grouped_ids(a, b), [["A", "B"]])
        for key in ("ft_type", "ligand_id", "ligand_name", "ligand_label", "ligand_part", "raw_ft_desc"):
            with self.subTest(field=key):
                self.assertEqual(self.grouped_ids(a, dict(b, **{key: "different"})), [["A"], ["B"]])
        empty = dict(ligand_id=None, ligand_name="", raw_ft_desc="   ")
        self.assertEqual(self.grouped_ids(dict(a, **empty), dict(b, **empty)), [["A"], ["B"]])
        self.assertEqual(self.grouped_ids(dict(a, **empty), dict(b, **empty, grounding_query=" WHERE does ATP bind?")),
                         [["A", "B"]])

    def test_grounding_role_polarity_specificity_and_number_guards(self):
        a = self.ft("A", [[1, 2]], "Shared function", kind="site")
        b = self.ft("B", [[3, 4]], "Shared function", kind="site")
        for left, right in (("Proton donor", "Proton acceptor"), ("N-terminal", "C-terminal"),
                            ("upstream", "downstream"), ("activation", "inhibition"), ("activating", "inhibitory"),
                            ("active", "inactive"), ("importer", "exporter"), ("entry", "exit"),
                            ("agonist", "antagonist"), ("pseudokinase", "kinase"), ("DNA", "RNA"),
                            ("zinc finger", "zinc binding"), ("first", "second"), ("1st", "third"),
                            ("second", "3rd"), ("pocket 1", "pocket 2"), ("site 4", "site 5"),
                            ("repeat 1", "repeat 2"), ("motif 2", "third motif"), ("domain 2", "domain 3"),
                            ("region 1", "region 3")):
            with self.subTest(left=left, right=right):
                for x, y in ((left, right), (right, left)):
                    self.assertEqual(self.grouped_ids(dict(a, grounding_query=f"Where is the {x} site?"),
                                                      dict(b, grounding_query=f"Where is the {y} site?")),
                                     [["A"], ["B"]])
        for word in ("another", "other", "additional", "further", "second"):
            self.assertEqual(self.grouped_ids(dict(a, grounding_query=f"Which {word} site binds the substrate?"),
                                              dict(b, grounding_query="Where does the substrate bind?")), [["A", "B"]])
        self.assertEqual(self.grouped_ids(dict(a, grounding_query="Where is the first pocket?"),
                                          dict(b, grounding_query="Which site binds at pocket 1?")), [["A", "B"]])

    def test_region_and_domain_evidence_merge_guards(self):
        for kind in ("region of interest", "domain"):
            with self.subTest(kind=kind):
                a = dict(self.ft("A", [[1, 2]], "Regulatory domain", kind=kind),
                         grounding_query="Which region mediates calcium regulation?",
                         evidence_quote="Calcium regulates this protein.")
                b = dict(a, instance_id="B", spans=[[5, 6]], grounding_query="Where does homooligomerization occur?",
                         evidence_quote="Forms a homooligomer.")
                self.assertEqual(self.grouped_ids(a, b), [["A"], ["B"]])
                for quote in ("", a["evidence_quote"]):
                    self.assertEqual(self.grouped_ids(a, dict(b, evidence_quote=quote)), [["A", "B"]])
                self.assertEqual(self.grouped_ids(a, dict(b, grounding_query="Where does calcium bind?")), [["A", "B"]])

    def test_grounding_transitive_groups_and_representative_fallback(self):
        def item(iid, start, raw, query):
            ft = self.ft(iid, [[start, start + 1]], raw, kind="site")
            return dict(ft, **keep(ft, "Functional site.", query))

        donor = item("d", 1, "Shared", "Which site is a proton donor?")
        neutral = item("n", 2, "Shared", "Which site transfers the proton?")
        acceptor = item("a", 3, "Shared", "Which site is a proton acceptor?")
        self.assertEqual(self.grouped_ids(acceptor, neutral, donor), [["d", "n"], ["a"]])
        left = item("l", 1, "Left", "Which additional residue contributes?")
        right = item("r", 7, "Right", "Which other residue participates?")
        bridge = item("b", 4, "Left", right["grounding_query"])
        separate = item("s", 3, "Separate", "Where does cleavage occur?")
        p = self.protein("P", [left, separate, bridge, right])
        rows = list(assemble.protein_rows(p, self.assignment("P"), set(), {}, [], assemble.empty_counts(), {}))
        first, second = [r for r in rows if r.get("task") == "grounding"]
        self.assertEqual(first["grounding_query"], left["grounding_query"])
        self.assertEqual([t["instance_id"] for t in first["target_instances"]], ["l", "b", "r"])
        self.assertEqual(second["target_instances"][0]["instance_id"], "s")

    def test_sampling_ratios_split_isolation_determinism_and_audit(self):
        proteins, splits, rewrites = [], [], []
        for split_name in assemble.SPLITS:
            for i in range(40):
                uid = f"{split_name}_{i:02d}"
                ft = self.ft(uid + "_1", name=f"ligand{i}", ligand=f"L{i}")
                proteins.append(self.protein(uid, [ft], str(i // 5), temporal=split_name == "temporal_new"))
                splits.append(self.assignment(uid, split_name))
                rewrites.append(dict(uid=uid, instances=[keep(ft, f"Binds ligand{i}.",
                                                               f"Where does ligand{i} bind {split_name}?")]))
        self.prepare(proteins[::-1], splits, rewrites[::-1])
        summary = self.run_assembly()
        self.assertEqual({p.name for p in self.out.iterdir() if p.is_dir()}, set(assemble.TASKS))
        for split_name in assemble.SPLITS:
            rows = self.rows("grounding", split_name)
            positives = {r["uid"]: r for r in rows if r["is_positive"]}
            negatives = [r for r in rows if not r["is_positive"]]
            self.assertEqual((len(positives), len(negatives)), (40, 22))
            self.assertEqual(Counter(r["negative_type"] for r in negatives), {assemble.HARD: 11, assemble.EASY: 11})
            self.assertEqual(len({(r["uid"], llm.norm_text(r["grounding_query"])) for r in rows}), len(rows))
            for r in negatives:
                source = positives[r["donor_uid"]]
                self.assertEqual(set(r), set(source))
                self.assertEqual(r["grounding_query"], source["grounding_query"])
                self.assertEqual(r["donor_instance_ids"], [source["target_instances"][0]["instance_id"]])
                self.assertNotEqual(r["uid"], r["donor_uid"])
                self.assertEqual((r["num_targets"], r["target_instances"], r["abstain"]), (0, [], True))
                self.assertFalse(r["unseen_ligand_in_train"] or r["has_discontinuous_target"] or
                                 r["has_experimental_gold_target"])
                family = int(r["uid"][-2:]) // 5
                shared = int(r["donor_uid"][-2:]) // 5 == family
                self.assertEqual(r["shared_family_ids"], [f"IPR{family}", f"PF{family}"] if shared else [])
            self.assertLessEqual(max(Counter(r["uid"] for r in negatives).values()), assemble.TARGET_LIMIT)
        report = (self.out / "audit_samples.md").read_text(encoding="utf-8")
        self.assertEqual(report.count("## "), 200)
        for label in ("test", "temporal_new", "train"):
            for kind in ("referring", "positive", assemble.HARD, assemble.EASY, "discovery"):
                self.assertIn(f"{label} / {kind} /", report)
        self.assertIn("Donor", report)
        self.assertNotIn("val /", report)
        first = {f.relative_to(self.out): f.read_bytes() for f in self.out.rglob("*") if f.is_file()}
        self.prepare(proteins, splits[::-1], rewrites)
        self.assertEqual(self.run_assembly(), summary)
        for name, content in first.items():
            self.assertEqual((self.out / name).read_bytes(), content, name)
        self.run_assembly("--seed", "91", "--audit-sample-count", "3")
        self.assertNotEqual(first[Path("grounding/train.jsonl.gz")], (self.out / "grounding/train.jsonl.gz").read_bytes())
        self.assertEqual((self.out / "audit_samples.md").read_text(encoding="utf-8").count("## "), 3)

    def donor(self, query="Which site binds ATP?", desc="Binds ATP.", *instances):
        group = [dict(ft, grounding_query=query, referring_description=desc) for ft in instances]
        return assemble.make_donor("D", llm.norm_text(query), group)

    def target(self, *instances, cc=None, name="Test protein", positive=None):
        p = self.protein("T", list(instances), cc=cc, name=name)
        queries = [llm.norm_text(positive)] if positive else []
        return assemble.ProteinIndex(p, dict(uid="T", split="train"), queries)

    def test_donor_filters_across_group_and_all_candidate_statuses(self):
        a = self.ft("A", raw="Alpha role", name="ATP", ligand="A")
        b = self.ft("B", raw="Second role", name="Zn(2+)", ligand="Z")
        for query in ("Where is the binding site?", "Where does ATP bind?"):
            self.assertIsNone(self.donor(query, "Coordinates ATP or zinc.", a, b))
        donor = self.donor("Where is the ATP or zinc binding site?", "Coordinates ATP or zinc.", a, b)
        self.assertTrue(assemble.compatible(donor, self.target(self.ft("F", name="FAD"))))
        for target in (self.target(positive="WHERE  IS THE ATP or zinc binding site?"),
                       self.target(dict(self.ft("X", raw=" SECOND role "), status="VALIDATION_REJECTED")),
                       self.target(dict(self.ft("X", ligand="Z"), status="INSUFFICIENT_EVIDENCE")),
                       self.target(self.ft("X", name="zinc")), self.target(name="Zinc transporter"),
                       self.target(cc={"function": ["Uses adenosine triphosphate."]}),
                       self.target(self.ft("X", raw="ATP-dependent transfer"))):
            with self.subTest(text=target.text):
                self.assertFalse(assemble.compatible(donor, target))
        for name in assemble.GENERIC_LIGANDS:
            ft = self.ft("placeholder", name=name, ligand="CHEBI:16541")
            self.assertIsNone(self.donor(f"Where does {name} bind?", "Binding site.", ft))
        self.assertIsNone(self.donor("Which residue forms the binding pocket?", "Binding site.", self.ft("Z")))

    def test_donor_query_requires_explicit_ligand(self):
        for name, mention in (("ATP", "ATP"), ("ATP", "adenosine triphosphate"),
                              ("[4Fe-4S] cluster", "4Fe-4S cluster"),
                              ("a bacteriochlorophyll", "bacteriochlorophyll"), ("an iron ion", "iron")):
            with self.subTest(name=name, mention=mention):
                d = self.donor(f"Which site binds {mention}?", f"Binds {name}.", self.ft("D", name=name))
                self.assertTrue(d.specific_ligand)
                self.assertTrue(assemble.compatible(d, self.target()))
                self.assertFalse(assemble.compatible(d, self.target(cc={"function": [f"Binds {mention}."]})))
        for name, query in (("ATP", "Where is the nucleotide-binding site?"),
                            ("ATP", "Where is the ATPase domain?"),
                            ("[4Fe-4S] cluster", "Which residue binds the iron-sulfur cluster?")):
            ft = self.ft("D", name=name, ligand="L", kind="active site")
            self.assertIsNone(self.donor(query, "Inactive precursor.", ft))
        id_only = self.donor("Which interface recruits chromatin?", "Binding site.", self.ft("I", ligand="L"))
        self.assertFalse(id_only.specific_ligand)
        self.assertFalse(assemble.compatible(id_only, self.target(name="Chromatin factor")))
        self.assertFalse(assemble.compatible(id_only, self.target(self.ft("T", ligand="L"))))

    def test_generalized_ligand_keeps_positive_and_polarity_conflicts(self):
        ft = self.ft("D", name="ATP", ligand="CHEBI:30616")
        query = "Where is the nucleotide-binding site?"
        self.prepare([self.protein("S", [ft])], [self.assignment("S")],
                     [dict(uid="S", instances=[keep(ft, "Binds ATP.", query)])])
        with patch.object(assemble, "negative_pairs", wraps=assemble.negative_pairs) as sample:
            self.run_assembly()
        self.assertEqual(sample.call_args_list[0].args[1], [])
        positive, = self.rows("grounding")
        self.assertEqual((positive["is_positive"], positive["grounding_query"]), (True, query))
        for query, target in (("Which active site binds a nucleotide?", self.target(cc={"domain": ["Pseudoenzyme"]})),
                              ("Which inactive site binds a nucleotide?", self.target(self.ft("A", kind="active site")))):
            d = self.donor(query, "Binds ATP.", ft)
            self.assertFalse(d.specific_ligand)
            self.assertEqual((d.ligand_names, d.ligand_ids), ({"atp"}, {"CHEBI:30616"}))
            self.assertTrue(assemble.compatible(d, target))
            self.assertFalse(assemble.compatible(d, self.target(name="Nucleotide transporter")))
            self.assertFalse(assemble.compatible(d, self.target(name="ATP transporter")))
            self.assertFalse(assemble.compatible(d, self.target(self.ft("L", ligand="CHEBI:30616"))))

    def test_polarity_reversal_and_catalytic_exclusion(self):
        active = self.ft("A", kind="active site")
        pseudo = self.donor("Which domain is a pseudokinase?", "This is a pseudokinase.", self.ft("D", kind="domain"))
        catalytic = self.donor("Which residue acts as proton donor?", "Proton donor.", active)
        other = self.donor("Which ATP site acts as nucleophile?", "Nucleophile.", self.ft("X", name="ATP"))
        true_enzyme = self.target(dict(active, status="VALIDATION_REJECTED"))
        catalytic_cc = {"catalytic activity": ["Substrate = product."]}
        inactive_cc = dict(catalytic_cc, domain=["The kinase is catalytically inactive."])
        self.assertTrue(assemble.compatible(pseudo, true_enzyme))
        self.assertFalse(assemble.compatible(pseudo, self.target(cc=inactive_cc)))
        self.assertFalse(assemble.compatible(pseudo, self.target(name="Inactive kinase")))
        for d in (catalytic, other):
            self.assertFalse(assemble.compatible(d, true_enzyme))
            self.assertFalse(assemble.compatible(d, self.target(cc=catalytic_cc)))
            self.assertFalse(assemble.compatible(d, self.target(active, cc=inactive_cc)))
            self.assertTrue(assemble.compatible(d, self.target(cc=inactive_cc)))
        self.assertFalse(assemble.compatible(pseudo, self.target()))
        self.assertFalse(assemble.compatible(catalytic, self.target(name="Proton transporter")))

    def test_only_query_polarity_bypasses_word_conflicts(self):
        active = self.target(self.ft("A", kind="active site"), name="Precursor cleavage enzyme")
        inactive = self.target(cc={"domain": ["Catalytically inactive kinase."]}, name="Cleavage factor")
        pseudo = self.donor("Which kinase domain?", "This is a pseudokinase.", self.ft("D", kind="domain"))
        cleavage = self.donor("Where does precursor cleavage occur?", "Cleaves the inactive precursor.",
                              self.ft("D", kind="site"))
        for d in (pseudo, cleavage):
            self.assertTrue(d.inactive)
            self.assertFalse(d.query_inactive or d.query_catalytic)
            self.assertFalse(assemble.compatible(d, active))
            self.assertFalse(assemble.compatible(d, inactive))
        implicit = self.donor("Which cleavage interface?", "Proton donor.", self.ft("C", kind="active site"))
        self.assertTrue(implicit.catalytic)
        self.assertFalse(implicit.query_catalytic)
        self.assertFalse(assemble.compatible(implicit, inactive))
        self.assertFalse(assemble.compatible(implicit, self.target(self.ft("A", kind="active site"))))
        explicit = self.donor("Which cleavage interface is catalytic?", "Proton donor.", self.ft("D", kind="site"))
        self.assertTrue(explicit.query_catalytic and assemble.compatible(explicit, inactive))

    def test_specificity_word_boundaries(self):
        donor = self.donor("Which RNA site binds ATP?", "Binds ATP.", self.ft("D", name="ATP"))
        for word in ("internal", "external", "maternal", "mRNA", "cDNA", "zinc fingers"):
            target = self.target(cc={"function": [word + " factor"]})
            self.assertFalse(target.specificity)
            self.assertTrue(assemble.compatible(donor, target))
        for word in ("RNA", "RNA-binding"):
            target = self.target(name=word + " factor")
            self.assertEqual(target.specificity, {"rna"})
            self.assertFalse(assemble.compatible(donor, target))
        self.assertEqual(assemble.specificity(set(), "DNA-binding zinc-finger"), {"dna", "zinc finger"})

    def mini_obo(self):
        path = self.root / "mini.obo"
        path.write_text("""format-version: 1.2
data-version: chebi/test

[Term]
id: CHEBI:30408
alt_id: CHEBI:24878

[Term]
id: CHEBI:64607
is_a: CHEBI:24878 ! parent given by alt_id

[Term]
id: CHEBI:49883
alt_id: CHEBI:21139
is_a: CHEBI:64607 ! intermediate

[Term]
id: CHEBI:old
alt_id: CHEBI:legacy
is_obsolete: true
replaced_by: CHEBI:21139

[Term]
id: CHEBI:60240

[Term]
id: CHEBI:18420
is_a: CHEBI:30412
is_a: CHEBI:60240 ! divalent metal cation

[Term]
id: CHEBI:61557

[Term]
id: CHEBI:30616
is_a: CHEBI:61557
relationship: related_to CHEBI:37565

[Term]
id: CHEBI:37565
is_a: CHEBI:61557

[Typedef]
id: ignored
is_a: CHEBI:30616
""", encoding="utf-8")
        return path

    def test_chebi_aliases_ancestors_and_compatible(self):
        chebi = assemble.ChebiOntology.from_obo(self.mini_obo())
        self.assertEqual(chebi.version, "chebi/test")
        self.assertEqual(chebi._ancestors, {})
        self.assertEqual(chebi.canonical("CHEBI:legacy"), "CHEBI:49883")
        self.assertEqual(chebi.canonical("CHEBI:24878"), "CHEBI:30408")
        closure = chebi.ancestors("CHEBI:old")
        self.assertEqual(closure, {"CHEBI:64607", "CHEBI:30408"})
        self.assertIs(chebi.ancestors("CHEBI:49883"), closure)
        self.assertEqual(len(chebi._ancestors), 1)
        self.assertEqual(chebi.ancestors("ignored"), set())
        self.assertTrue(chebi.related({"CHEBI:21139"}, {"CHEBI:49883"}))
        self.assertTrue(chebi.related({"CHEBI:37565", "CHEBI:legacy"}, {"CHEBI:24878"}))
        self.assertFalse(chebi.related({"CHEBI:30616"}, {"CHEBI:37565"}))
        for parent, child, name, specific in (
                ("CHEBI:30408", "CHEBI:49883", "iron-sulfur cluster", "[4Fe-4S] cluster"),
                ("CHEBI:60240", "CHEBI:18420", "divalent metal cation", "Mg(2+)"),
                ("CHEBI:61557", "CHEBI:30616", "a ribonucleoside 5'-triphosphate", "ATP")):
            for a, b in ((parent, child), (child, parent)):
                with self.subTest(a=a, b=b):
                    self.assertTrue(chebi.related({a}, {b}))
                    # An ID-only target isolates the ontology from the text filter.
                    ligand = specific if a == child else name
                    d = self.donor(f"Which site binds {ligand}?", "Binding.", self.ft("D", name=ligand, ligand=a))
                    target = self.target(self.ft("T", ligand=b))
                    self.assertTrue(assemble.compatible(d, target))
                    self.assertFalse(assemble.compatible(d, target, chebi))
        donor = self.donor("Where does Mg(2+) bind?", "Binds magnesium.",
                           self.ft("D", name="Mg(2+)", ligand="CHEBI:18420"))
        generic = self.target(self.ft("T", name="a divalent metal cation", ligand="CHEBI:60240"))
        self.assertFalse(assemble.compatible(donor, generic, chebi))

    def test_chebi_cli_filters_relatives_and_keeps_hard_siblings(self):
        proteins, splits, rewrites = [], [], []
        for uid, split_name, name, cid in (("I", "train", "iron-sulfur cluster", "CHEBI:30408"),
                                            ("F", "train", "[4Fe-4S] cluster", "CHEBI:legacy"),
                                            ("A", "val", "ATP", "CHEBI:30616"),
                                            ("G", "val", "GTP", "CHEBI:37565")):
            ft = self.ft(uid, name=name, ligand=cid)
            proteins.append(self.protein(uid, [ft]))
            splits.append(self.assignment(uid, split_name))
            rewrites.append(dict(uid=uid, instances=[keep(ft, f"Binds {name}.", f"Where does {name} bind?")]))
        self.prepare(proteins, splits, rewrites)
        args = ["--hard-neg-fraction", "1"]
        control = self.run_assembly(*args)
        self.assertEqual(control["splits"]["train"][assemble.HARD], 1)
        obo = self.mini_obo()
        with patch.object(assemble.ChebiOntology, "from_obo", wraps=assemble.ChebiOntology.from_obo) as load:
            summary = self.run_assembly(*args, "--chebi-obo", str(obo))
        load.assert_called_once_with(obo)
        self.assertEqual(summary["chebi_obo_version"], "chebi/test")
        self.assertEqual(summary["splits"]["train"]["grounding_negative"], 0)
        self.assertEqual(summary["splits"]["train"]["negative_shortfall"], 1)
        negative, = [r for r in self.rows("grounding", "val") if r["abstain"]]
        self.assertEqual(negative["negative_type"], assemble.HARD)
        self.assertEqual({negative["uid"], negative["donor_uid"]}, {"A", "G"})

    def test_assembly_with_both_qc_options_is_byte_reproducible(self):
        manifest = self.root / "manifest.jsonl"
        args = ["--isoform-manifest", str(manifest), "--chebi-obo", str(self.mini_obo()),
                "--hard-neg-fraction", "1", "--seed", "71"]
        proteins, splits, rewrites, removed = [], [], [], []
        for uid, name, cid in (("A", "ATP", "CHEBI:30616"), ("G", "GTP", "CHEBI:37565")):
            left = self.ft(uid + "_l", [[1, 2]], name=name, ligand=cid)
            right = self.ft(uid + "_r", [[8, 9]], name=name, ligand=cid)
            bad = self.ft(uid + "_x", [[4, 5]], name="triphosphate", ligand="CHEBI:61557")
            removed.append(dict(instance_id=bad["instance_id"], location_sequences=[uid + "-2"]))
            proteins.append(self.protein(uid, [right, bad, left]))
            splits.append(self.assignment(uid))
            rewrites.append(dict(uid=uid, instances=[
                keep(left, f"Binds {name}.", f"Which additional residue binds {name}?"),
                keep(right, f"Binds {name}.", f"Where does {name} bind?"), insufficient(bad)]))
        write_jsonl(manifest, removed[::-1])
        self.prepare(proteins, splits, rewrites)
        summary = self.run_assembly(*args)
        self.assertEqual(summary["isoform_qc_filtered"]["total"], 2)
        self.assertEqual(summary["multi_target_grounding_positives"], 2)
        positive_a, positive_g, negative = self.rows("grounding")
        self.assertEqual(negative["negative_type"], assemble.HARD)
        source = positive_a if negative["donor_uid"] == "A" else positive_g
        self.assertEqual(negative["grounding_query"], source["grounding_query"])
        self.assertNotIn("additional", negative["grounding_query"])
        self.assertEqual(negative["donor_instance_ids"], [t["instance_id"] for t in source["target_instances"]])

        def snapshot():
            return {p.relative_to(self.out): p.read_bytes() for p in self.out.rglob("*") if p.is_file()}

        first = snapshot()
        write_jsonl(manifest, removed)
        for row in proteins + rewrites:
            row["instances"].reverse()
        self.prepare(proteins[::-1], splits[::-1], rewrites[::-1])
        self.out = self.root / "repeat"
        self.args[-1] = str(self.out)
        self.assertEqual(self.run_assembly(*args), summary)
        self.assertEqual(snapshot(), first)

    def test_hard_polarity_pair_precedes_ligand_pairs(self):
        proteins, splits, labels = [], [], []
        for ft, description, query in (
                (self.ft("A", kind="domain", raw="Catalytically inactive"),
                 "A predicted pseudokinase.", "Which domain is a pseudokinase?"),
                (self.ft("B", kind="active site"),
                 "A proton donor.", "Which active site acts as proton donor?"),
                (self.ft("C", name="ATP"), "Binds ATP.", "Where does ATP bind?"),
                (self.ft("D", name="FAD"), "Binds FAD.", "Where does FAD bind?")):
            uid = ft["instance_id"]
            proteins.append(self.protein(uid, [ft]))
            splits.append(self.assignment(uid))
            labels.append(dict(uid=uid, instances=[keep(ft, description, query)]))
        self.prepare(proteins, splits, labels)
        self.run_assembly("--grounding-neg-ratio", "0.2", "--hard-neg-fraction", "1")
        negative, = [r for r in self.rows("grounding") if r["abstain"]]
        self.assertEqual(negative["negative_type"], assemble.HARD)
        self.assertEqual({negative["uid"], negative["donor_uid"]}, {"A", "B"})

    def test_specific_terms_nucleic_acids_and_zinc_fingers(self):
        generic_ft = self.ft("D", kind="domain")
        d = self.donor("Where is the chromatin remodeling interface?", "Recruits chromatin.", generic_ft)
        self.assertTrue(assemble.compatible(d, self.target()))
        self.assertFalse(assemble.compatible(d, self.target(cc={"function": ["Chromatin factor"]})))
        for keyword, ft_type in (("DNA", "DNA-binding region"), ("RNA", "RNA-binding region"),
                                 ("zinc finger", "zinc finger region")):
            ft = self.ft("L", name="ATP", kind=ft_type)
            for query in ("Where does ATP bind?", f"Which {keyword} site binds ATP?"):
                donor = self.donor(query, "Binds ATP.", ft if keyword not in query else dict(ft, ft_type="site"))
                self.assertTrue(assemble.compatible(donor, self.target()))
                self.assertFalse(assemble.compatible(donor, self.target(self.ft("X", kind=ft_type))))
                self.assertFalse(assemble.compatible(donor, self.target(name=keyword + " factor")))

    def test_no_cross_split_fallback_and_pfam_only(self):
        proteins, assignments, rewrites = [], [], []
        for uid in "ABCD":
            ft = self.ft(uid, name="partner" + uid)
            p = self.protein(uid, [ft], family=uid)
            proteins.append(p)
            assignments.append(self.assignment(uid, "test" if uid == "D" else "train"))
            rewrites.append(dict(uid=uid, instances=[keep(ft, "Binding site.", f"Where is partner{uid}?")]))
        self.prepare(proteins, assignments, rewrites)
        summary = self.run_assembly("--hard-neg-fraction", "1")
        train = summary["splits"]["train"]
        self.assertEqual((train[assemble.HARD], train[assemble.EASY], train["hard_shortfall"]), (0, 2, 2))
        self.assertEqual(summary["splits"]["test"]["negative_shortfall"], 1)
        self.assertTrue(all(r["is_positive"] for r in self.rows("grounding", "test")))
        proteins[0]["pfam_ids"] = proteins[1]["pfam_ids"]
        self.prepare(proteins, assignments, rewrites)
        self.run_assembly("--hard-neg-fraction", "1")
        negatives = [r for r in self.rows("grounding") if not r["is_positive"]]
        self.assertEqual([r["shared_family_ids"] for r in negatives], [["PFB"], ["PFB"]])

    def test_input_alignment_spans_and_cli_errors(self):
        ft = self.ft("one")
        p, s = self.protein("A", [ft]), self.assignment("A")
        r = dict(uid="A", instances=[insufficient(ft)])
        for ps, ss, rs in (([p, p], [s], [r]), ([p], [s, s], [r]), ([p], [s], [r, r]),
                           ([p], [], [r]), ([p], [s], []), ([p], [s], [dict(r, uid="B")]),
                           ([p], [dict(s, split="other")], [r]),
                           ([dict(p, instances=[ft, ft])], [s], [r]),
                           ([p], [s], [dict(r, instances=r["instances"] * 2)]),
                           ([p], [s], [dict(r, instances=[dict(insufficient(ft), instance_id="other")])]),
                           ([p], [s], [dict(r, instances=[dict(insufficient(ft), status="MISSING")])])):
            self.prepare(ps, ss, rs)
            with self.assertRaises(ValueError):
                self.run_assembly()
        for spans in ([], [[0, 0]], [[-1, 3]], [[0, 51]], [[1, 2], [2, 4]], [[1, 4], [3, 6]],
                      [[4, 5], [0, 1]], [[True, 2]], [[0, 2.0]], [[1]], [0, 1]):
            self.prepare([dict(p, instances=[dict(ft, spans=spans)])], [s], [r])
            with self.subTest(spans=spans), self.assertRaisesRegex(ValueError, "spans"):
                self.run_assembly()
        for option, value in (("--grounding-neg-ratio", "1"), ("--grounding-neg-ratio", "nan"),
                              ("--hard-neg-fraction", "1.1"), ("--audit-sample-count", "-1")):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_assembly(option, value)

    def test_leakage_and_streaming_audit(self):
        ft = self.ft("K", raw="Residues 20-30")
        good = keep(ft, "This site binds the partner.", "Where does the partner bind?", "6 to 8 copper ions")

        def setup_label(label):
            p = self.protein("A", [ft], name="AA9 family lytic polysaccharide monooxygenase")
            p["organism"] = "Magnaporthe oryzae (strain 70-15)"
            self.prepare([p], [self.assignment("A")], [dict(uid="A", instances=[label])])

        for field in ("referring_description", "grounding_query"):
            for text in ("coordinates 20–21", "residue 22", "IPR012345", "PF12345"):
                setup_label(dict(good, **{field: text}))
                with self.assertRaisesRegex(ValueError, field):
                    self.run_assembly()
        setup_label(good)
        summary = self.run_assembly()
        self.assertEqual(summary["source_fields_cleared_for_leakage"], {"raw_ft_desc": 1, "evidence_quote": 1})
        self.assertEqual(summary["catalog_name_pattern_hits_retained"], {"protein_name": 1, "organism": 1})
        seq, = llm.read_jsonl(self.out / "sequences.jsonl.gz")
        self.assertTrue(seq["protein_name"].startswith("AA9"))
        ref, = self.rows("referring")
        self.assertEqual((ref["raw_ft_desc"], ref["evidence_quote"]), ("", ""))
        g, = self.rows("grounding")
        discovery, = self.rows("discovery")
        splits = {"A": self.assignment("A"), "B": self.assignment("B", "test")}
        for broken in (dict(seq, protein_name="PF12345"), dict(seq, protein_name="residue 22"),
                       dict(g, split="test"), dict(g, is_positive=False, donor_uid="A"),
                       dict(g, is_positive=False, donor_uid="B"), dict(g, grounding_query="Where is PF12345?"),
                       dict(ref, spans=[[0, 51]]), dict(ref, evidence_quote="position 5"),
                       dict(discovery, ignore_spans=[[0, 4], [4, 9]]),
                       dict(discovery, ignore_spans=[[1, 2]]),
                       dict(discovery, target_instances=[dict(ref, referring_description="IPR012345")])):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                list(assemble.validate_assembled_dataset([broken], splits))


if __name__ == "__main__":
    unittest.main()
