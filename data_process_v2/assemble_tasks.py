"""Assemble the frozen Swiss-Prot labels into Referring, Grounding and Discovery."""
import argparse
import gzip
import json
import random
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import cached_property, lru_cache
from pathlib import Path
from typing import NamedTuple

if __package__:
    from . import llm_label_rewriter_and_validator as llm
else:
    import llm_label_rewriter_and_validator as llm


SPLITS = ("train", "val", "test", "temporal_new")
TASKS = ("referring", "grounding", "discovery")
STATUSES = ("KEEP", "INSUFFICIENT_EVIDENCE", "VALIDATION_REJECTED")
HARD, EASY = "hard_same_family", "easy_cross_family"
GENERIC_LIGANDS = {"a protein", "a divalent metal cation", "metal cation", "cation",
                   "anion", "substrate", "cofactor"}
STOP_WORDS = llm.FILLER | set((
    "what where locate identify find show point out please can you me does do occur appear lie "
    "how who could would should "
    "enzyme catalytic activity active binding pocket residue residues subunit chain complex "
    "reaction substrate product ion metal"
).split())
PLACEHOLDER_WORDS = STOP_WORDS | set("divalent cation anion cofactor bind binds".split())
CATALYTIC = re.compile(r"active site|proton donor|proton acceptor|nucleophile|cataly|charge relay|transition state")
DIGIT = re.compile(r"\d")
SPLIT_FIELDS = ("split", "homology_tier", "max_fident_to_train", "has_same_ipr_in_train")
FAMILY_FIELDS = ("interpro_ids", "pfam_ids")
TARGET_FIELDS = ("instance_id", "ft_type", "spans", "is_experimental_gold", "eco_codes",
                 "raw_ft_desc", "ligand_name", "ligand_id", "ligand_label", "ligand_part", "source_basis")


def shard_paths(folder):
    paths = {}
    for path in sorted(folder.glob("shard_*.jsonl*")):
        match = re.fullmatch(r"(shard_.+)\.jsonl(\.gz)?", path.name)
        if match and path.is_file() and (match[2] or match[1] not in paths):
            paths[match[1]] = path
    if not paths:
        raise ValueError(f"No rewrite shards in {folder}")
    return [paths[key] for key in sorted(paths)]


def validate_spans(spans, length, context, allow_empty=False):
    if not isinstance(spans, list) or (not spans and not allow_empty):
        raise ValueError(f"{context}: invalid spans {spans!r}")
    previous = -1
    for pair in spans:
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(x) is not int for x in pair)
                or not previous < pair[0] < pair[1] <= length):
            raise ValueError(f"{context}: invalid spans {spans!r} for length {length}")
        previous = pair[1]


def merge_spans(instances):
    merged = []
    for start, end in sorted(pair for ft in instances for pair in ft["spans"]):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def position(ft):
    return ft["spans"][0][0], ft["spans"][-1][1], ft["instance_id"]


@lru_cache(maxsize=8192)
def leaks(value):
    # Both Step 4 patterns require at least one digit.
    if not DIGIT.search(value):
        return False
    text = llm.norm_text(value)
    return bool(llm.COORDINATE.search(text) or llm.DB_CODE.search(text))


def check_text(value, field, context):
    if not isinstance(value, str) or not value.strip() or leaks(value):
        raise ValueError(f"{context}: empty or leaking {field}")


def unique_rows(paths, source):
    seen = set()
    for path in paths:
        for row in llm.read_jsonl(path):
            uid = row.get("uid")
            if not isinstance(uid, str) or not uid or uid in seen:
                raise ValueError(f"{source}: missing or duplicate uid {uid!r}")
            seen.add(uid)
            yield uid, row


def by_instance(row):
    result = {}
    if not isinstance(row.get("instances"), list):
        raise ValueError(f"{row['uid']}: missing instances")
    for ft in row["instances"]:
        iid = ft.get("instance_id")
        if not isinstance(iid, str) or not iid or iid in result:
            raise ValueError(f"{row['uid']}: missing or duplicate instance_id {iid!r}")
        result[iid] = ft
    return result


def load_inputs(args, filtered_instances=None):
    """Validate the full join before filtering, optionally collecting the QC rows."""
    splits = {}
    for uid, row in unique_rows([args.splits_jsonl], "splits"):
        if row.get("split") not in SPLITS:
            raise ValueError(f"{uid}: invalid split {row.get('split')}")
        splits[uid] = {key: row.get(key) for key in SPLIT_FIELDS}

    proteins = {}
    all_ids = set()
    for uid, p in unique_rows([args.proteins_jsonl], "proteins"):
        length = p.get("length")
        if type(length) is not int or length <= 0 or len(p["sequence"]) != length:
            raise ValueError(f"{uid}: invalid sequence length")
        p.pop("evidence_map", None)
        for iid, ft in by_instance(p).items():
            if iid in all_ids:
                raise ValueError(f"{uid}: duplicate instance_id {iid}")
            all_ids.add(iid)
            validate_spans(ft.get("spans"), length, iid)
            ft.pop("spans_1based_str", None)
        p["instances"].sort(key=position)
        proteins[uid] = p
    del all_ids
    if proteins.keys() != splits.keys():
        raise ValueError(f"proteins/splits uid mismatch: {min(proteins.keys() ^ splits.keys())}")

    pending = set(proteins)
    for uid, row in unique_rows(shard_paths(args.rewritten_dir), "rewritten"):
        if uid not in proteins:
            raise ValueError(f"unexpected rewritten uid {uid}")
        pending.remove(uid)
        p = proteins[uid]
        labels = by_instance(row)
        if labels.keys() != {ft["instance_id"] for ft in p["instances"]}:
            raise ValueError(f"{uid}: instance_id mismatch")
        for ft in p["instances"]:
            iid = ft["instance_id"]
            label = labels[iid]
            if "spans" in label:
                validate_spans(label["spans"], p["length"], iid)
                if label["spans"] != ft["spans"]:
                    raise ValueError(f"{iid}: inconsistent spans")
            if label.get("status") not in STATUSES:
                raise ValueError(f"{iid}: invalid status")
            ft["status"] = label["status"]
            if ft["status"] == "KEEP":
                if label.get("source_basis") not in ("FT_ONLY", "FT_PLUS_CC"):
                    raise ValueError(f"{iid}: invalid source_basis")
                for key in ("referring_description", "grounding_query"):
                    check_text(label.get(key), key, iid)
                    ft[key] = label[key]
                ft["source_basis"] = label["source_basis"]
                ft["evidence_quote"] = label.get("evidence_quote") or ""
    if pending:
        raise ValueError(f"missing rewritten uid {min(pending)}")
    manifest = getattr(args, "isoform_manifest", None)
    if manifest is not None:
        removed = filter_isoforms(proteins, splits, manifest)
        if filtered_instances is not None:
            filtered_instances.extend(removed)
    train_ligands = {ft["ligand_id"] for uid, p in proteins.items() if splits[uid]["split"] == "train"
                     for ft in p["instances"] if ft["status"] == "KEEP" and ft.get("ligand_id")}
    return proteins, splits, train_ligands


def filter_isoforms(proteins, splits, manifest_path):
    """Remove whole instances, including pockets with mixed coordinate systems."""
    manifest = {}
    for row in llm.read_jsonl(manifest_path):
        iid = row.get("instance_id")
        if not isinstance(iid, str) or not iid.strip():
            raise ValueError(f"{manifest_path}: missing instance_id")
        manifest[iid] = row.get("location_sequences") or []
    removed = []
    for uid, protein in proteins.items():
        retained = []
        for ft in protein["instances"]:
            iid = ft["instance_id"]
            if iid in manifest:
                removed.append(dict(uid=uid, split=splits[uid]["split"], instance_id=iid,
                                    status=ft["status"], ft_type=ft["ft_type"], spans=ft["spans"],
                                    location_sequences=manifest[iid]))
            else:
                retained.append(ft)
        protein["instances"] = retained
    return sorted(removed, key=lambda r: (r["uid"], r["instance_id"]))


def write_isoform_report(removed, manifest_path, out):
    if manifest_path is not None:
        with (out / "isoform_filtered_instances.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in removed:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dict(total=len(removed), by_status=dict(Counter(r["status"] for r in removed)),
                by_split=dict(Counter(r["split"] for r in removed)),
                manifest_path=str(manifest_path) if manifest_path is not None else None)


class ChebiOntology:
    """Only is_a edges imply containment. Cache closures for queried IDs only."""

    def __init__(self):
        self.version = None
        self._aliases = {}
        self._parents = defaultdict(list)
        self._ancestors = {}

    @classmethod
    def from_obo(cls, path):
        ontology = cls()
        section = cid = None
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if line.startswith("["):
                    section, cid = line, None
                elif section is None and line.startswith("data-version:"):
                    ontology.version = line.partition(":")[2].strip()
                elif section == "[Term]" and line.startswith(("id:", "alt_id:", "replaced_by:", "is_a:")):
                    tag, _, value = line.partition(":")
                    ref = value.split(None, 1)[0]
                    if tag == "id":
                        cid = ref
                    elif cid is None:
                        raise ValueError(f"{path}: missing term ID before {line}")
                    elif tag == "alt_id":
                        ontology._aliases[ref] = cid
                    elif tag == "replaced_by":
                        ontology._aliases[cid] = ref
                    else:
                        ontology._parents[cid].append(ref)
        return ontology

    def canonical(self, cid):
        if cid not in self._aliases:
            return cid
        seen = set()
        while cid in self._aliases:
            if cid in seen:
                raise ValueError(f"Cyclic ChEBI replacement for {cid}")
            seen.add(cid)
            cid = self._aliases[cid]
        return cid

    def ancestors(self, cid):
        cid = self.canonical(cid)
        if cid not in self._ancestors:
            seen = {cid}
            pending = [cid]
            while pending:
                for ref in self._parents.get(pending.pop(), ()):
                    parent = self.canonical(ref)
                    if parent not in seen:
                        seen.add(parent)
                        pending.append(parent)
            seen.remove(cid)
            self._ancestors[cid] = frozenset(seen)
        return self._ancestors[cid]

    def related(self, ids_a, ids_b):
        a = {self.canonical(cid) for cid in ids_a}
        b = {self.canonical(cid) for cid in ids_b}
        return (not a.isdisjoint(b) or any(not self.ancestors(cid).isdisjoint(b) for cid in a)
                or any(not self.ancestors(cid).isdisjoint(a) for cid in b))


def negated(text):
    return bool(llm.NEGATION.search(text) or llm.INACTIVE.search(text))


SPECIFICITY = (
    ("dna", "DNA-binding region", re.compile(r"\bdna\b", re.I)),
    ("rna", "RNA-binding region", re.compile(r"\brna\b", re.I)),
    ("zinc finger", "zinc finger region", re.compile(r"\bzinc[- ]finger\b", re.I)),
)


def specificity(types, text):
    return {keyword for keyword, ft_type, pattern in SPECIFICITY
            if ft_type in types or pattern.search(text)}


class ProteinIndex:
    """Negative filters use the original FT and CC, including all non-KEEP records."""

    def __init__(self, protein, common, queries):
        self.common = common
        self.name = protein.get("protein_name", "")
        self.families = frozenset(protein["interpro_ids"] + protein["pfam_ids"])
        instances = protein["instances"]
        types = {ft["ft_type"] for ft in instances}
        self.raw = {llm.norm_text(ft.get("raw_ft_desc") or "") for ft in instances}
        self.ligand_ids = {ft["ligand_id"] for ft in instances if ft.get("ligand_id")}
        self.has_ligand = any((ft.get("ligand_id") or ft.get("ligand_name")) and
                              llm.norm_text(ft.get("ligand_name") or "") not in GENERIC_LIGANDS
                              for ft in instances)
        self.queries = set(queries)
        parts = [llm.cc_text(protein)]
        for ft in instances:
            parts.extend([ft.get("raw_ft_desc") or "", ft.get("ligand_name") or ""])
        annotation = llm.norm_text(" ".join(parts))
        self.text = (llm.norm_text(self.name) + " " + annotation).strip()
        self.has_site = "active site" in types
        self.catalytic_cc = bool(protein.get("cc_texts", {}).get("catalytic activity"))
        self.negated = negated(self.text)
        self.inactive = self.negated and bool(llm.INACTIVE.search(annotation))
        self.active = not self.negated and (self.has_site or self.catalytic_cc)
        self.specificity = specificity(types, self.text)

    @cached_property
    def words(self):
        return llm.word_set(self.text)


class Donor(NamedTuple):
    uid: str
    query: str
    normalized: str
    ids: tuple
    spans: tuple
    raw: set
    ligand_ids: set
    ligand_names: set
    specific_ligand: bool
    inactive: bool
    catalytic: bool
    query_inactive: bool
    query_catalytic: bool
    specificity: set
    words: set


@lru_cache(maxsize=4096)
def ligand_forms(name):
    name = llm.norm_text(name)
    bare = re.sub(r"^an? ", "", name)
    unbracketed = re.sub(r"\[([^\[\]]+)\]", r"\1", bare)
    return tuple(dict.fromkeys((name, bare, unbracketed)))


def query_mentions_ligand(name, text):
    text = llm.norm_text(text)
    return any(llm.mentions_ligand(form, text) for form in ligand_forms(name))


def make_donor(uid, normalized, group):
    types = {ft["ft_type"] for ft in group}
    raw = {llm.norm_text(ft.get("raw_ft_desc") or "") for ft in group} - {""}
    names, ids = set(), set()
    generic = False
    for ft in group:
        name = llm.norm_text(ft.get("ligand_name") or "")
        # Generic placeholders may themselves have ChEBI IDs in Swiss-Prot.
        if name in GENERIC_LIGANDS:
            generic = True
            continue
        if name:
            names.add(name)
        if ft.get("ligand_id"):
            ids.add(ft["ligand_id"])
    query_inactive = negated(normalized)
    inactive = (query_inactive or any(map(negated, raw)) or
                any(negated(llm.norm_text(ft["referring_description"])) for ft in group))
    query_catalytic = not inactive and bool(CATALYTIC.search(normalized))
    catalytic = query_catalytic or (not inactive and "active site" in types)
    ligand_in_query = bool(names) and all(query_mentions_ligand(name, normalized) for name in names)
    if names and not (ligand_in_query or query_inactive or query_catalytic):
        return None
    words = set() if ligand_in_query else llm.word_set(normalized) - STOP_WORDS
    if generic and not (names or ids or inactive or "active site" in types):
        if not any(llm.word_set(r) - PLACEHOLDER_WORDS for r in raw):
            return None
    if not (names or ids or inactive or catalytic) and len(words) < 2:
        return None
    query = next(ft["grounding_query"] for ft in group if llm.norm_text(ft["grounding_query"]) == normalized)
    return Donor(uid, query, normalized, tuple(ft["instance_id"] for ft in group),
                 tuple(ft["spans"] for ft in group), raw, ids, names, ligand_in_query, inactive, catalytic,
                 query_inactive, query_catalytic, specificity(types, normalized), words)


@lru_cache(maxsize=4096)
def ligand_terms(name):
    """Necessary substrings for Step 4's mentions_ligand, not a boundary test."""
    terms = []
    for form in ligand_forms(name):
        root = re.sub(r"(?:\(\d*[+-]\)|\d*[+-]| (?:ion|cation|anion))$", "", form).strip()
        terms.extend((root or form,) + llm.SYNONYMS.get(root, ()))
    return tuple(terms)


def compatible(donor, target, chebi=None):
    if donor.uid == target.common["uid"] or donor.normalized in target.queries:
        return False
    if not donor.raw.isdisjoint(target.raw) or not donor.ligand_ids.isdisjoint(target.ligand_ids):
        return False
    if chebi is not None and donor.ligand_ids and target.ligand_ids:
        if chebi.related(donor.ligand_ids, target.ligand_ids):
            return False
    if donor.inactive and target.negated:
        return False
    if donor.catalytic and (target.has_site or (target.catalytic_cc and not target.inactive)):
        return False
    if not donor.specificity.isdisjoint(target.specificity):
        return False
    # Even a generalized catalytic query retains the ligand conflict checks.
    for name in donor.ligand_names:
        if any(term in target.text for term in ligand_terms(name)) and query_mentions_ligand(name, target.text):
            return False
    if donor.specific_ligand:
        return True
    if (donor.query_inactive and target.active) or (donor.query_catalytic and target.inactive):
        return True
    return len(donor.words) >= 2 and donor.words.isdisjoint(target.words)


# A pass visits at most this many targets per donor, independent of family size.
PROBE_LIMIT = 32
TARGET_LIMIT = 4
DONOR_LIMIT = 3
QUERY_LIMIT = 32


def family_candidates(rng, families, buckets):
    """Round-robin random slices, so a very large family cannot swamp smaller ones."""
    pools = [buckets[key] for key in sorted(families) if key in buckets]
    rng.shuffle(pools)
    slices = []
    for pool in pools[:PROBE_LIMIT]:
        start = rng.randrange(len(pool))
        slices.append((pool, start))
    probes = 0
    for offset in range(PROBE_LIMIT):
        if not slices:
            break
        remaining = []
        for pool, start in slices:
            yield pool[(start + offset) % len(pool)]
            probes += 1
            if probes == PROBE_LIMIT:
                return
            if offset + 1 < len(pool):
                remaining.append((pool, start))
        slices = remaining


def negative_pairs(index, donors, desired, hard_goal, rng, chebi=None):
    """All state, including diversity limits and donor pools, is local to one split."""
    if not desired or not donors:
        return
    families, active, inactive, ligands = (defaultdict(list) for _ in range(4))
    targets = list(index)
    rng.shuffle(targets)
    for uid in targets:
        t = index[uid]
        for family in t.families:
            families[family].append(uid)
            if t.active:
                active[family].append(uid)
            if t.inactive and not t.has_site:
                inactive[family].append(uid)
            if t.has_ligand:
                ligands[family].append(uid)
    used = defaultdict(set)
    by_donor, by_query = Counter(), Counter()
    rng.shuffle(donors)
    n = 0
    # Prefer explicit polarity reversals, then ligand-bearing pairs. The general
    # hard pass and the easy fallback still apply exactly the same exclusions.
    for mode in ("polarity", "ligands", "family", "cross"):
        goal = desired if mode == "cross" else hard_goal
        for _ in range(DONOR_LIMIT if mode in ("family", "cross") else 1):
            if n >= goal:
                break
            before = n
            for d in donors:
                key = (d.uid, d.normalized)
                if by_donor[key] >= DONOR_LIMIT or by_query[d.normalized] >= QUERY_LIMIT:
                    continue
                source = index[d.uid]
                if mode == "cross":
                    candidates = rng.sample(targets, min(PROBE_LIMIT, len(targets)))
                else:
                    if mode == "polarity":
                        if not (d.query_inactive or d.query_catalytic):
                            continue
                        buckets = active if d.query_inactive else inactive
                    elif mode == "ligands":
                        if not d.specific_ligand:
                            continue
                        buckets = ligands
                    else:
                        buckets = families
                    candidates = family_candidates(rng, source.families, buckets)
                visited = set()
                for uid in candidates:
                    if uid in visited or len(used[uid]) >= TARGET_LIMIT or d.normalized in used[uid]:
                        continue
                    visited.add(uid)
                    t = index[uid]
                    if mode == "cross" and not source.families.isdisjoint(t.families):
                        continue
                    if not compatible(d, t, chebi):
                        continue
                    used[uid].add(d.normalized)
                    by_donor[key] += 1
                    by_query[d.normalized] += 1
                    n += 1
                    shared = sorted(t.families & source.families, key=lambda v: (not v.startswith("IPR"), v))
                    yield t, d, shared
                    break
                if n >= goal:
                    break
            if before == n:
                break


def grounding(common, sample_id, query, targets, unseen=False, donor=None, shared=None):
    positive = donor is None
    return dict(common, sample_id=sample_id, task="grounding", grounding_query=query,
                is_positive=positive, abstain=not positive,
                negative_type=None if positive else (HARD if shared else EASY),
                num_targets=len(targets), target_instances=targets,
                has_discontinuous_target=any(ft["is_discontinuous"] for ft in targets),
                has_experimental_gold_target=any(ft["is_experimental_gold"] for ft in targets),
                unseen_ligand_in_train=unseen, donor_uid=None if positive else donor.uid,
                donor_instance_ids=[] if positive else list(donor.ids), shared_family_ids=shared or [])


def empty_counts():
    return dict(proteins=0, referring=0, discovery=0, grounding_positive=0, grounding_negative=0,
                multi_target_grounding_positives=0, hard_same_family=0, easy_cross_family=0,
                **dict.fromkeys(STATUSES, 0))


def clean_source(ft, key, omissions):
    # Never edit a verbatim quotation into a new claim. Suppress the entire
    # offending field, retaining its ID for recovery from the frozen inputs.
    value = ft.get(key) or ""
    if value and leaks(value):
        omissions[key].append(ft["instance_id"])
        return ""
    return value


CONTINUATION = re.compile(r"\b(?:additional|another|other|second|third|further)\b")
OPPOSITES = tuple((re.compile(r"\b(?:" + left + r")\b"), re.compile(r"\b(?:" + right + r")\b"))
                  for left, right in (
                      ("donor", "acceptor"), ("n-terminal", "c-terminal"), ("upstream", "downstream"),
                      ("activating|activation", "inhibitory|inhibition"), ("active", "inactive"),
                      ("importer", "exporter"), ("entry", "exit"), ("agonist", "antagonist"),
                  ))
ORDINALS = {word: i for i, word in enumerate((
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth"
).split(), 1)}
ORDINAL_WORD = re.compile(r"\b(?:" + "|".join(ORDINALS) + r")\b")
NUMBERED_LOCATION = re.compile(r"\b(?:site|pocket|repeat|motif|domain|region)\s+(\d+)\b")
NUMERIC_ORDINAL = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b")


def location_numbers(query):
    numbers = {ORDINALS[word] for word in ORDINAL_WORD.findall(query)}
    numbers.update(map(int, NUMBERED_LOCATION.findall(query)))
    numbers.update(map(int, NUMERIC_ORDINAL.findall(query)))
    return numbers


def structured_key(ft):
    ligand_id = ft.get("ligand_id") or ""
    name, label, part, raw = (llm.norm_text(ft.get(key) or "")
                              for key in ("ligand_name", "ligand_label", "ligand_part", "raw_ft_desc"))
    if ligand_id or name or raw:
        return ft["ft_type"], ligand_id, name, label, part, raw
    return None


def merge_compatible(q1, ft1, q2, ft2):
    if negated(q1) != negated(q2) or specificity({ft1["ft_type"]}, q1) != specificity({ft2["ft_type"]}, q2):
        return False
    for left, right in OPPOSITES:
        if (left.search(q1) and right.search(q2)) or (right.search(q1) and left.search(q2)):
            return False
    n1, n2 = location_numbers(q1), location_numbers(q2)
    if n1 and n2 and n1 != n2:
        return False
    if ft1["ft_type"] == ft2["ft_type"] and ft1["ft_type"] in ("region of interest", "domain"):
        e1, e2 = ft1.get("evidence_quote"), ft2.get("evidence_quote")
        if e1 and e2 and e1 != e2 and (llm.word_set(q1) - STOP_WORDS).isdisjoint(llm.word_set(q2)):
            return False
    return True


def grounding_groups(by_query):
    """Keep exact-query groups intact and join them by shared FT annotations."""
    if len(by_query) <= 1:
        return [sorted(features, key=position) for features in by_query.values()]
    components = {q: [q] for q in by_query}
    by_key = defaultdict(list)
    for q, features in by_query.items():
        for ft in features:
            key = structured_key(ft)
            if key is None:
                continue
            current = components[q]
            for previous in by_key[key]:
                other = components[previous]
                if current is other:
                    break
                # A neutral paraphrase must not bridge two conflicting roles.
                if all(merge_compatible(a, x, b, y) for a in current for b in other
                       for x in by_query[a] for y in by_query[b]):
                    other.extend(current)
                    for member in current:
                        components[member] = other
                    break
            else:
                by_key[key].append(q)

    groups = []
    for q, members in components.items():
        if q == members[0]:
            group = sorted((ft for member in members for ft in by_query[member]), key=position)
            groups.append(group)
    return sorted(groups, key=lambda group: position(group[0]))


def protein_rows(p, split_row, train_ligands, index, donors, stats, omissions):
    uid = p["uid"]
    common = dict(split_row, uid=uid, length=p["length"], is_temporal_new=p["is_temporal_new"])
    families = {key: p[key] for key in FAMILY_FIELDS}
    counts = Counter(ft["status"] for ft in p["instances"])
    for status, count in counts.items():
        stats[status] += count
    stats["proteins"] += 1
    info = {key: p.get(key) for key in ("sequence", "entry_name", "protein_name", "organism", "created",
                                       "c70_cluster_id", "c70_keep_reason")}
    yield dict(common, **info, **families, num_keep_instances=counts["KEEP"],
               num_insufficient_instances=counts["INSUFFICIENT_EVIDENCE"],
               num_rejected_instances=counts["VALIDATION_REJECTED"])

    by_query = defaultdict(list)
    kept, ignored, target_by_id = [], [], {}
    unseen_ids = set()
    for ft in p["instances"]:
        iid, spans = ft["instance_id"], ft["spans"]
        if ft["status"] != "KEEP":
            ignored.append(dict(instance_id=iid, ft_type=ft["ft_type"], spans=spans, status=ft["status"]))
            continue
        by_query[llm.norm_text(ft["grounding_query"])].append(ft)
        target = {key: ft.get(key) for key in TARGET_FIELDS}
        target.update(is_discontinuous=len(spans) > 1, residue_count=sum(e - s for s, e in spans),
                      raw_ft_desc=clean_source(ft, "raw_ft_desc", omissions))
        target_by_id[iid] = target
        desc = dict(target, referring_description=ft["referring_description"])
        kept.append(desc)
        if ft.get("ligand_id") and ft["ligand_id"] not in train_ligands:
            unseen_ids.add(iid)
        stats["referring"] += 1
        yield dict(common, **desc, **families, task="referring", sample_id=f"ref_{iid}",
                   evidence_quote=clean_source(ft, "evidence_quote", omissions),
                   unseen_ligand_in_train=iid in unseen_ids)

    index[uid] = ProteinIndex(p, common, by_query)
    if kept:
        stats["discovery"] += 1
        yield dict(common, task="discovery", sample_id=f"dis_{uid}", num_targets=len(kept),
                   target_instances=kept, ignore_instances=ignored, ignore_spans=merge_spans(ignored))
    for number, group in enumerate(grounding_groups(by_query), 1):
        query = next((ft["grounding_query"] for ft in group
                      if not CONTINUATION.search(llm.norm_text(ft["grounding_query"]))), group[0]["grounding_query"])
        targets = [target_by_id[ft["instance_id"]] for ft in group]
        donor = make_donor(uid, llm.norm_text(query), group)
        if donor is not None:
            donors.append(donor)
        stats["grounding_positive"] += 1
        stats["multi_target_grounding_positives"] += len(group) > 1
        yield grounding(common, f"gnd_pos_{uid}_{number:03d}", query, targets,
                        any(ft["instance_id"] in unseen_ids for ft in group))


def validate_catalog_names(row, hits):
    # Swiss-Prot names are identifiers. AA9, 26Aa and strain numbers such as
    # 70-15 match the broad coordinate pattern. Keep and count these only in
    # catalog metadata. No such exceptions apply to task text.
    for key in ("entry_name", "protein_name", "organism"):
        value = row.get(key) or ""
        if not leaks(value):
            continue
        text = llm.norm_text(value)
        if llm.DB_CODE.search(text):
            raise ValueError(f"{row['uid']}: database code in {key}")
        for match in llm.COORDINATE.finditer(text):
            token = match[0]
            if (not re.fullmatch(r"\d+\s*-\s*\d+|aa(?:[a-z]{1,3}[- ]?)?\d+|\d+aa", token)
                    and not (key == "organism" and "strain" in text and re.fullmatch(r"aa \d+", token))):
                raise ValueError(f"{row['uid']}: unexpected coordinate in {key}: {token}")
        if hits is not None:
            hits[key] += 1


def validate_assembled_dataset(rows, splits, catalog_hits=None):
    """Audit a stream before serialization. Every uid must match its unique master split."""
    for row in rows:
        uid, split, length = row["uid"], row["split"], row["length"]
        if split not in SPLITS or uid not in splits or splits[uid]["split"] != split:
            raise ValueError(f"{uid}: unexpected or cross-split uid in {split}")
        task = row.get("task")
        if task is None:
            if len(row["sequence"]) != length:
                raise ValueError(f"{uid}: invalid length")
            validate_catalog_names(row, catalog_hits)
            yield row
            continue
        if task == "grounding":
            check_text(row["grounding_query"], "grounding_query", uid)
            if not row["is_positive"]:
                donor = row["donor_uid"]
                if donor == uid or donor not in splits or splits[donor]["split"] != split:
                    raise ValueError(f"{uid}: invalid donor_uid {donor}")
                if (not row["abstain"] or row["target_instances"] or row["num_targets"] or
                        row["negative_type"] != (HARD if row["shared_family_ids"] else EASY)):
                    raise ValueError(f"{uid}: invalid abstention")
        if task == "discovery":
            for ft in row["ignore_instances"]:
                validate_spans(ft["spans"], length, ft["instance_id"])
            validate_spans(row["ignore_spans"], length, uid, allow_empty=True)
            if row["ignore_spans"] != merge_spans(row["ignore_instances"]):
                raise ValueError(f"{uid}: invalid ignore_spans union")
        for ft in ([row] if task == "referring" else row["target_instances"]):
            iid = ft["instance_id"]
            validate_spans(ft["spans"], length, iid)
            if task != "grounding":
                check_text(ft.get("referring_description"), "referring_description", iid)
            for key in ("evidence_quote", "raw_ft_desc", "ligand_name", "ligand_label", "ligand_part"):
                if ft.get(key) and leaks(ft[key]):
                    raise ValueError(f"{iid}: leaking {key}")
        yield row


class AuditSamples:
    """Reservoirs per split and task subtype, with balanced redistribution of empty strata."""

    def __init__(self, count, seed):
        self.count = count
        self.rng = random.Random(seed)
        self.seen = Counter()
        self.bins = {(split, kind): [] for split in ("test", "temporal_new", "train")
                     for kind in ("referring", "positive", HARD, EASY, "discovery")}

    def offer(self, row, name, source=None, donor=None, target=None):
        kind = row.get("task")
        if kind == "grounding":
            kind = row["negative_type"] or "positive"
        key = row["split"], kind
        if not self.count or key not in self.bins:
            return
        bucket = self.bins[key]
        self.seen[key] += 1
        slot = len(bucket) if len(bucket) < self.count else self.rng.randrange(self.seen[key])
        if slot >= self.count:
            return
        lines = [f"**{name}** ({row['uid']}, {row['length']} aa)"]
        if row["task"] == "grounding":
            lines.append("Query — " + row["grounding_query"])
        if donor is not None:
            shared = ", ".join(row["shared_family_ids"]) or "none"
            lines.append(f"Abstain. Shared families — {shared}")
            examples = sorted(target.queries)[:2]
            lines.append("Target positive queries (up to two) — " + (" / ".join(examples) or "none"))
            lines.append(f"Donor — {source.name} ({donor.uid}, {source.common['length']} aa)")
            for iid, spans in zip(donor.ids, donor.spans):
                lines.append(f"- {iid} · {spans}")
        else:
            for ft in ([row] if kind == "referring" else row["target_instances"]):
                lines.append(f"- {ft['instance_id']} · {ft['ft_type']} · {ft['spans']} "
                             + ft.get("referring_description", ft["raw_ft_desc"]))
            if kind == "discovery":
                lines.append(f"Ignore — {row['ignore_spans']}")
        entry = (row["sample_id"], "\n\n".join(lines))
        if slot == len(bucket):
            bucket.append(entry)
        else:
            bucket[slot] = entry

    def write(self, path):
        buckets = [items for items in self.bins.values() if items]
        for items in buckets:
            self.rng.shuffle(items)
        result = ["# FragLLM 抽检样本", "坐标采用从 0 开始的左闭右开区间。",
                  "Grounding 的 positive 样本列出查询对应的所有位置。hard_same_family 和 "
                  "easy_cross_family 分别表示同家族和跨家族阴性样本。阴性样本中的坐标属于供体，目标蛋白应拒答。"]
        n = 0
        for i in range(max(map(len, buckets), default=0)):
            for (split, kind), items in self.bins.items():
                if n >= self.count or i >= len(items):
                    continue
                sample_id, body = items[i]
                n += 1
                result.extend([f"## {n}. {split} / {kind} / {sample_id}", body])
        path.write_text("\n\n".join(result) + "\n", encoding="utf-8")
        return n


def assemble(args):
    removed = []
    proteins, splits, train_ligands = load_inputs(args, removed)
    obo_path = getattr(args, "chebi_obo", None)
    chebi = ChebiOntology.from_obo(obo_path) if obo_path is not None else None
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    isoform_qc = write_isoform_report(removed, getattr(args, "isoform_manifest", None), out)
    audit = AuditSamples(args.audit_sample_count, args.seed)
    stats = {s: empty_counts() for s in SPLITS}
    index = {s: {} for s in SPLITS}
    donors = {s: [] for s in SPLITS}
    omissions = defaultdict(list)
    catalog_hits = Counter()
    with ExitStack() as stack:
        def writer(path):
            raw = stack.enter_context(path.open("wb"))
            return stack.enter_context(gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=1))

        sequences = writer(out / "sequences.jsonl.gz")
        streams = {}
        for task in TASKS:
            (out / task).mkdir(exist_ok=True)
            for split in SPLITS:
                streams[task, split] = writer(out / task / (split + ".jsonl.gz"))

        def emit(rows, name, source=None, donor=None, target=None):
            for row in validate_assembled_dataset(rows, splits, catalog_hits):
                stream = streams[row["task"], row["split"]] if "task" in row else sequences
                line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                stream.write((line + "\n").encode("utf-8"))
                audit.offer(row, name, source, donor, target)

        for uid in sorted(proteins):
            p = proteins.pop(uid)
            split = splits[uid]["split"]
            rows = protein_rows(p, splits[uid], train_ligands, index[split], donors[split], stats[split], omissions)
            emit(rows, p["protein_name"])

        for split in SPLITS:
            counts = stats[split]
            ratio = args.grounding_neg_ratio
            pos = counts["grounding_positive"]
            goal = round(pos * ratio / (1.0 - ratio))
            hard_goal = round(goal * args.hard_neg_fraction)
            pool = index.pop(split)
            rng = random.Random(f"{args.seed}/{split}")
            pairs = negative_pairs(pool, donors.pop(split), goal, hard_goal, rng, chebi)
            for number, (target, d, shared) in enumerate(pairs, 1):
                row = grounding(target.common, f"gnd_neg_{split}_{number:06d}", d.query, [], donor=d, shared=shared)
                emit([row], target.name, pool[d.uid], d, target)
                counts[row["negative_type"]] += 1
                counts["grounding_negative"] += 1
            neg = counts["grounding_negative"]
            counts.update(target_neg=goal, target_hard=hard_goal, negative_shortfall=goal - neg,
                          hard_shortfall=hard_goal - counts[HARD], grounding=pos + neg,
                          actual_neg_ratio=neg / (pos + neg) if pos else 0.0,
                          actual_hard_fraction=counts[HARD] / neg if neg else 0.0)
            del pool

    summary = dict(
        seed=args.seed, grounding_neg_ratio=args.grounding_neg_ratio, hard_neg_fraction=args.hard_neg_fraction,
        isoform_qc_filtered=isoform_qc, chebi_obo_version=chebi.version if chebi is not None else None,
        multi_target_grounding_positives=sum(c["multi_target_grounding_positives"] for c in stats.values()),
        total_proteins=len(splits), splits=stats,
        total_instances=sum(c[k] for c in stats.values() for k in STATUSES),
        status_counts={k: sum(c[k] for c in stats.values()) for k in STATUSES},
        task_counts={k: sum(c[k] for c in stats.values()) for k in TASKS},
        excluded_zero_keep_proteins_by_split={s: c["proteins"] - c["discovery"] for s, c in stats.items()},
        source_fields_cleared_for_leakage={key: len(values) for key, values in omissions.items()},
        catalog_name_pattern_hits_retained=dict(catalog_hits),
        audit_sample_count=audit.write(out / "audit_samples.md"),
    )
    print(json.dumps(summary, indent=2))
    summary["cleared_instance_ids_by_field"] = dict(omissions)
    (out / "assembly_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("proteins-jsonl", "splits-jsonl", "rewritten-dir", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--isoform-manifest", type=Path, default=None)
    parser.add_argument("--chebi-obo", type=Path, default=None)
    parser.add_argument("--grounding-neg-ratio", type=float, default=0.35)
    parser.add_argument("--hard-neg-fraction", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-sample-count", type=int, default=200)
    args = parser.parse_args(argv)
    if not 0 <= args.grounding_neg_ratio < 1 or not 0 <= args.hard_neg_fraction <= 1:
        parser.error("grounding-neg-ratio must be in [0, 1) and hard-neg-fraction in [0, 1]")
    if args.audit_sample_count < 0:
        parser.error("audit-sample-count must be nonnegative")
    return assemble(args)


if __name__ == "__main__":
    main()
