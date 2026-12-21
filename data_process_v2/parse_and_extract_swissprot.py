"""Stream Swiss-Prot XML and retain functional instances in half-open coordinates."""
import argparse
import gzip
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import date
from pathlib import Path

FUNCTIONAL_FT_TYPES = {
    "active site", "binding site", "site", "region of interest",
    "short sequence motif", "DNA-binding region", "zinc finger region", "domain", "repeat",
}
CC_TYPES = {
    "function", "catalytic activity", "cofactor", "activity regulation",
    "subunit", "domain", "PTM",
}
GOLD = {"ECO:0000269", "ECO:0007744"}
UNCERTAIN = {"uncertain", "less than", "greater than", "unknown"}
DISORDER_FUNCTION = re.compile(
    r"bind|interact|regulat|cataly|activat|inhibit|recruit|mediates?|required for|"
    r"phosphoryl|cleav|recognition|localiz|signal|targeting|dimer|oligomer|"
    r"transcription|transport|degrad|ubiquitin|anchor|assembly|stabili[sz]|phase separation", re.I
)


def xml_files(inputs):
    for source in map(Path, inputs):
        if source.is_dir():
            for item in sorted(source.iterdir(), key=lambda p: p.name):
                if item.is_file() and item.name.endswith((".xml", ".xml.gz")):
                    yield item
        elif source.is_file() and source.name.endswith((".xml", ".xml.gz")):
            yield source
        else:
            raise ValueError("Expected an XML file or directory: %s" % source)


def text(node):
    return "".join(node.itertext()).strip() if node is not None else ""


def comments(entry):
    result = {}
    for comment in entry.findall("{*}comment"):
        kind = comment.get("type")
        if kind not in CC_TYPES:
            continue
        lines = []
        if kind == "catalytic activity":
            lines.extend(map(text, comment.findall("{*}reaction/{*}text")))
            for direction in comment.findall("{*}physiologicalDirection"):
                value = " ".join(filter(None, [direction.get("value"), text(direction)]))
                if value:
                    lines.append("Physiological direction: " + value)
        elif kind == "cofactor":
            names = list(filter(None, map(text, comment.findall("{*}cofactor/{*}name"))))
            if names:
                lines.append("Cofactors: " + ", ".join(names))
        lines.extend(map(text, comment.findall("{*}text")))
        for line in lines:
            if line:
                result.setdefault(kind, []).append(line)
    return result


def location(feature, length, canonical_sequences=None):
    loc = feature.find("{*}location")
    if loc is None:
        return None
    loc_seq = (loc.get("sequence") or "").strip()
    if loc_seq and (canonical_sequences is None or loc_seq not in canonical_sequences):
        return None
    pos = loc.find("{*}position")
    ends = (pos, pos) if pos is not None else (loc.find("{*}begin"), loc.find("{*}end"))
    if any(n is None or n.get("status") in UNCERTAIN for n in ends):
        return None
    try:
        begin, end = (int(n.get("position", "")) for n in ends)
    except ValueError:
        return None
    return [begin - 1, end] if 1 <= begin <= end <= length else None


def merge_spans(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and merged[-1][1] >= start:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def extract_instances(entry, uid, length, evidence):
    instances, pockets = [], {}
    canonical_sequences = {uid}
    for isoform in entry.iterfind("{*}comment[@type='alternative products']/{*}isoform"):
        if isoform.find("{*}sequence[@type='displayed']") is not None:
            canonical_sequences.update(text(node) for node in isoform.findall("{*}id"))
    for feature in entry.findall("{*}feature"):
        kind = feature.get("type")
        if kind not in FUNCTIONAL_FT_TYPES:
            continue
        desc = feature.get("description", "").strip()
        if kind == "region of interest" and (
            not desc or (desc.lower().startswith("disordered") and not DISORDER_FUNCTION.search(desc))
        ):
            continue
        span = location(feature, length, canonical_sequences)
        if span is None:
            continue
        name = text(feature.find("{*}ligand/{*}name"))
        ref = feature.find("{*}ligand/{*}dbReference")
        ligand_id = ref.get("id", "").strip() if ref is not None else ""
        label = text(feature.find("{*}ligand/{*}label"))
        part = text(feature.find("{*}ligandPart/{*}name"))
        key = (ligand_id, name.lower(), label, part)
        group = kind == "binding site" and (ligand_id or name)
        inst = pockets.get(key) if group else None
        if inst is None:
            inst = dict(ft_type=kind, ligand_name=name, ligand_id=ligand_id,
                        ligand_label=label, ligand_part=part, spans=[], eco_codes=[], descriptions=[])
            instances.append(inst)
            if group:
                pockets[key] = inst
        inst["spans"].append(span)
        if desc:
            inst["descriptions"].append(desc)
        inst["eco_codes"].extend(evidence[k] for k in feature.get("evidence", "").split() if k in evidence)

    for inst in instances:
        inst["spans"] = merge_spans(inst["spans"])
        inst["spans_1based_str"] = ", ".join(
            str(s + 1) if e == s + 1 else f"{s + 1}..{e}" for s, e in inst["spans"]
        )
        inst["raw_ft_desc"] = "; ".join(dict.fromkeys(inst.pop("descriptions")))
        inst["eco_codes"] = list(dict.fromkeys(inst["eco_codes"]))
        inst["is_experimental_gold"] = bool(GOLD.intersection(inst["eco_codes"]))
    instances.sort(key=lambda i: (i["spans"][0][0], i["spans"][-1][1], i["ft_type"], i["ligand_label"]))
    for index, inst in enumerate(instances, 1):
        inst["instance_id"] = f"{uid}_inst_{index:02d}"
    return instances


def parse_entry(entry, temporal_cutoff="2025-01-01"):
    # ElementTree's {*} matches both namespaced and unqualified tags (Python 3.8+).
    uid = text(entry.find("{*}accession"))
    if not uid:
        raise ValueError("Swiss-Prot entry missing primary accession")
    sequence = "".join(text(entry.find("{*}sequence")).split()).upper()
    created = entry.get("created", "")
    name = ""
    for source in ("recommendedName", "submittedName", "alternativeName"):
        name = text(entry.find("{*}protein/{*}" + source + "/{*}fullName"))
        if name:
            break
    evidence = {e.get("key"): e.get("type") for e in entry.findall("{*}evidence")
                if e.get("key") and e.get("type")}
    refs = {"InterPro": {}, "Pfam": {}}
    for ref in entry.iterfind(".//{*}dbReference"):
        if ref.get("type") in refs and ref.get("id"):
            refs[ref.get("type")][ref.get("id")] = None
    return dict(
        uid=uid, entry_name=text(entry.find("{*}name")), protein_name=name,
        organism=text(entry.find("{*}organism/{*}name[@type='scientific']")),
        created=created, modified=entry.get("modified", ""), is_temporal_new=created >= temporal_cutoff,
        sequence=sequence, length=len(sequence), interpro_ids=list(refs["InterPro"]),
        pfam_ids=list(refs["Pfam"]), evidence_map=evidence, cc_texts=comments(entry),
        instances=extract_instances(entry, uid, len(sequence), evidence),
    )


def iter_proteins(path, cutoff):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        context = ET.iterparse(stream, events=("start", "end"))
        _, root = next(context)
        for event, elem in context:
            if event == "end" and elem.tag.rsplit("}", 1)[-1] == "entry":
                try:
                    protein = parse_entry(elem, cutoff)
                finally:
                    elem.clear()
                    root.clear()
                yield protein


def extract(xml_inputs, out_dir, temporal_cutoff="2025-01-01"):
    cutoff = date.fromisoformat(temporal_cutoff).isoformat()
    files = list(xml_files(xml_inputs))
    if not files:
        raise ValueError("No .xml or .xml.gz inputs")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seen, counts = set(), Counter()
    summary = dict(total_parsed=0, valid_proteins=0, total_instances=0,
                   discontinuous_instances=0, temporal_new_proteins=0, experimental_gold_instances=0)
    with gzip.open(out / "proteins_with_instances.jsonl.gz", "wt", encoding="utf-8", newline="\n") as data, \
            (out / "sequences_with_instances.fasta").open("w", encoding="ascii", newline="\n") as fasta:
        for path in files:
            for p in iter_proteins(path, cutoff):
                summary["total_parsed"] += 1
                uid = p["uid"]
                if uid in seen:
                    continue
                seen.add(uid)
                if not p["instances"]:
                    continue
                summary["valid_proteins"] += 1
                summary["temporal_new_proteins"] += p["is_temporal_new"]
                for inst in p["instances"]:
                    counts[inst["ft_type"]] += 1
                    summary["total_instances"] += 1
                    summary["discontinuous_instances"] += len(inst["spans"]) > 1
                    summary["experimental_gold_instances"] += inst["is_experimental_gold"]
                data.write(json.dumps(p, ensure_ascii=False) + "\n")
                fasta.write(">%s\n%s\n" % (uid, p["sequence"]))
    summary.update(unique_proteins=len(seen), ft_type_counts=dict(sorted(counts.items())), temporal_cutoff=cutoff)
    (out / "extract_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml-inputs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--temporal-cutoff", default="2025-01-01")
    args = parser.parse_args(argv)
    print(json.dumps(extract(args.xml_inputs, args.out_dir, args.temporal_cutoff), indent=2))


if __name__ == "__main__":
    main()
