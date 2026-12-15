"""B-only text audit. No model, scene, selector, assignment or write permission.

Freeze the prompt-only reading before inspecting evaluation labels. The two
relations below are hypotheses about roles, not proof that an instance exists.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from scenesmith.scenebenchmark_critic.intent_compiler import prompt_catalog

from .opportunity import daily
from .oriented import register
from .responses_wire import digest, require, sha
from .run import CSV, ROOT, package, verify, write

CSV_SHA = "1cee1fb5ee2e62b60a56de46fa2366f45d101d54668862c0a114f5200b838303"
FAMILY_SHA = "6e6bdbb76bb83359a763c7bf811f43f6afb7a6311c85107b81cb20ff9a324be9"
CENSUS_SHA = "a17c50e7026188cd10925addbf6b1c84b9fd10065fb25306b0fff571bf936b70"
HISTORY_SHA = "eadb7905b2dc29ce6429352d5a82bca9385c72bfd0280aedadf5e4e7e281a3f9"
FRONT = re.compile(r"\bin front of\b", re.IGNORECASE)
# Only the moving phrase has to fit a closed grammar. Never infer that
# unrelated clauses are satisfied. In particular "faces" is not "in front".
_SUBJECT = r"(?:a|the) (?:(?:racing-style|rectangular|glass|wooden|black|white|leather) )*(?P<subject>(?:gaming )?chair|coffee table)"
_ANCHOR = r"(?:a|the) (?P<anchor>(?:gaming )?desk|sofa|couch)"
_LOAD = r"(?: (?P<load>holds .+))?[.!]?"
_FORWARD = re.compile(
    rf"{_SUBJECT} (?:is (?:positioned )?|stands |sits )?in front of {_ANCHOR}{_LOAD}",
    re.IGNORECASE,
)
_INVERTED = re.compile(rf"in front of {_ANCHOR}, {_SUBJECT}{_LOAD}", re.IGNORECASE)
# Also keep possible competing uses of the same floor and carrier. These
# are review flags, not a claim about timing, occupancy or exact placement.
_CUES = {
    "desk": {
        "support": r"\bdesk (?:supports|sits [^,]*, its surface arranged with)\b",
        "anchor_to_window": r"\bunder (?:the |a (?:narrow )?)window\b",
        "shared_floor": r"\bacross (?:from )?the desk\b",
    },
    "sofa": {
        "support": r"\bcoffee table\b.*\bholds\b",
        "floor_layer": r"\brug\b",
        "anchor_orientation": r"\b(?:couch|sofa) fac(?:es|ing)\b",
        "shared_floor": r"\b(?:long side of|beside|next to) the (?:couch|sofa)\b",
    },
}


def _other(sentence: str) -> str:
    """Triage on the local subject, never on a room-wide keyword."""
    left, right = FRONT.split(sentence.lower())
    if re.search(r"\b(?:mat|rug) (?:lies |sits |covers the floor )?$", left):
        return "layer_reference_unknown" if right.startswith(" it") else "layer"
    if re.search(r"\bdoor\b.*\bstuffed animals\b", right):
        return "multiple_at_door"
    if re.match(r" (?:a |the )?(?:wide )?window\b", right):
        return "window_anchor"
    if re.search(r"\bbucket lies $", left):
        return "container_support"
    if re.search(r"\bkeyboard and a mouse rest $", left):
        return "paired_peripherals"
    return "unresolved"


def public_front(prompt: str) -> dict:
    """Retain every sentence and raw character offset, including ambiguous ones."""
    catalog, _, normalized = prompt_catalog(prompt)
    tokens = iter(re.finditer(r"\S+", prompt))
    spans = {}
    for key, text in catalog.items():
        raw = [next(tokens) for _ in text.split()]
        lo, hi = raw[0].start(), raw[-1].end()
        require(" ".join(prompt[lo:hi].split()) == text, "unbound span")
        spans[key] = {"span": [lo, hi], "raw": prompt[lo:hi]}
    out = {
        "prompt_sha256": sha(prompt.encode()),
        "normalized": normalized,
        "evidence": spans,
        "kind": "unresolved",
        "missing": ["state_permission", "visible_binding", "safety", "follow_up"],
    }
    keys = [k for k, v in catalog.items() if FRONT.search(v)]
    if len(keys) != 1 or len(FRONT.findall(" ".join(prompt.split()))) != 1:
        return out
    key = keys[0]
    out["source"] = key
    clause = catalog[key]
    match = _FORWARD.fullmatch(clause) or _INVERTED.fullmatch(clause)
    if not match:
        out["kind"] = _other(clause)
        return out
    subject, anchor = match["subject"].lower(), match["anchor"].lower()
    group = "desk" if anchor.endswith("desk") else "sofa"
    if (group == "desk") != subject.endswith("chair"):
        return out
    # A second mention of the moving role or more than one possible
    # antecedent needs an independent reading. A desk lamp isn't a desk.
    head = r"chairs?" if group == "desk" else r"coffee tables?"
    target = (
        r"desks?(?! (?:lamp|pad|chair)\b)"
        if group == "desk"
        else r"(?:sofas?|couches|couch)"
    )
    rest = " ".join(v for k, v in catalog.items() if k != key)
    antecedents = [
        m
        for m in re.finditer(rf"\b{target}\b", rest, re.IGNORECASE)
        if not rest[: m.start()].lower().endswith("the ")
    ]
    if (
        len(re.findall(rf"\b{head}\b", " ".join(prompt.split()), re.IGNORECASE)) != 1
        or len(antecedents) != 1
        or antecedents[0][0].lower() != anchor.split()[-1]
        or not re.search(
            r"\b(?:a|an) (?:[\w-]+ ){0,5}$",
            rest[: antecedents[0].start()],
            re.IGNORECASE,
        )
        or not re.search(rf"\bthe {re.escape(anchor)}\b", clause, re.IGNORECASE)
        or re.search(r"\b(?:not|never|must|don't|instead)\b", clause, re.IGNORECASE)
    ):
        return out
    cues = {
        cue: [k for k, v in catalog.items() if re.search(expr, v, re.IGNORECASE)]
        for cue, expr in _CUES[group].items()
    }
    # Use original surface names for baseline diagnosis only. Do not let
    # normalization rewrite the source sentence or silently fix its marks.
    try:
        old = register(prompt, subject, anchor, anchor, offline=True)
        legacy = old["semantics"]["primary"]["grounding"]["source_id"] == key
    except ValueError:
        legacy = False
    out.update(
        kind="chair_desk" if group == "desk" else "coffee_table_sofa",
        subject=subject,
        anchor=anchor,
        order="inverted" if match.re is _INVERTED else "direct",
        cues=cues,
        check_load=bool(match["load"]),
        legacy_direct=legacy,
    )
    return out


def _pinned(path: Path, expected: str) -> dict:
    raw = path.read_bytes()
    require(sha(raw) == expected, "metadata digest mismatch")
    return json.loads(raw)


def _rows(path: Path) -> dict[int, tuple[dict, str]]:
    raw = path.read_bytes()
    require(sha(raw) == CSV_SHA, "wrong corpus")
    lines = raw.splitlines(keepends=True)
    reader = csv.DictReader(raw.decode("utf-8-sig").splitlines(keepends=True))
    require(reader.fieldnames and "Description" in reader.fieldnames, "bad csv")
    start = reader.line_num
    out = {}
    for r in reader:
        row_sha = sha(b"".join(lines[start : reader.line_num]))
        start = reader.line_num
        i = int(r["ID"])
        if (
            i > 100
            and r["Difficulty"] == "hard"
            and r["SceneScope"] == "single_room"
            and (r["OORel"].strip() or r["OARel"].strip())
        ):
            require(i not in out, "duplicate ID")
            out[i] = (r, row_sha)
    return out


def _reconcile(root: Path, rows: dict, census: dict, history: dict) -> None:
    """Rebuild the two different denominators from metadata only, on AFS."""
    index = (
        root
        / "tmp/sceneexpert_loop/pi_434_20261214_e5a1cb8/src/tmp/sceneexpert_loop/pi_cold_text_first_20261211/family_review.json"
    )
    refs = _pinned(index, FAMILY_SHA)["campaigns"]
    splits = defaultdict(set)
    selected = {i: [] for i in census["train_front"]}
    registered = Counter()
    seen = set()
    campaigns = set()
    for ref in refs:
        p = root / ref["path"]
        require(
            p.resolve().is_relative_to(root.resolve()) and p not in campaigns,
            "campaign path",
        )
        campaigns.add(p)
        pool = {}
        for task in _pinned(p, ref["sha256"])["tasks"]:
            if (
                task.get("dataset_namespace", "sceneeval500") != "sceneeval500"
                or task.get("sceneeval_id") is None
            ):
                continue
            i = int(task["sceneeval_id"])
            splits[i].add(task["split"])
            if i in selected and task["split"] == "train":
                require(task["task_id"] not in pool, "duplicate task")
                pool[task["task_id"]] = i
        if not pool:
            continue
        registered.update(pool.values())
        for f in sorted(p.parent.glob("attempts/attempt_*/selected_tasks.json")):
            name = f.relative_to(root).as_posix()
            require(
                f.resolve().is_relative_to(root.resolve()) and name not in seen,
                "ambiguous selection file",
            )
            seen.add(name)
            raw = f.read_bytes()
            tasks = json.loads(raw)
            require(type(tasks) is list, "unreadable selection")
            for task in tasks:
                if isinstance(task, dict) and task.get("task_id") in pool:
                    i = pool[task["task_id"]]
                    if i == task.get("sceneeval_id"):
                        selected[i].append([name, sha(raw)])
    train = {i for i in rows if splits[i] == {"train"}}
    require(
        len(refs) == census["campaigns"]
        and len(train) == census["train"]
        and sorted(
            i
            for i in train
            if FRONT.search(" ".join(rows[i][0]["Description"].split()))
        )
        == census["train_front"],
        "split drift",
    )
    require(
        len(seen) == history["files"]
        and digest(selected) == history["index_sha"]
        and {str(i): n for i, n in registered.items()} == history["registered"]
        and {str(i): len(v) for i, v in selected.items()} == history["selected"],
        "exposure drift",
    )


def _quantity_conflicts(row: dict) -> list[dict]:
    """Separate label audit after reading the prompt. Never repair labels."""
    exact = {
        x[2]: int(x[1])
        for v in row["ObjCount"].split(";")
        if len(x := v.strip().split(",")) == 3 and x[0] == "eq"
    }
    return [
        {"category": x[-1], "count": exact[x[-1]], "relation": v.strip()}
        for v in row["OORel"].split(";")
        if len(x := v.strip().split(",")) == 6
        and x[0] == "eq"
        and x[-1] in exact
        and int(x[1]) > exact[x[-1]]
    ]


def survey(metadata: Path, *, project: Path | None = None) -> dict:
    """Audit all registered TRAIN-only front texts, with optional live metadata reconciliation."""
    rows = _rows(CSV)
    data, consumer = (
        ("data.json", "consumer.json")
        if project is None
        else (
            "src/tmp/pi_data_aehXwcM9/result.json",
            "src/tmp/pi_consumer_J7jjVBVG/result.json",
        )
    )
    census = _pinned(metadata / data, CENSUS_SHA)["census"]
    history = _pinned(metadata / consumer, HISTORY_SHA)["history"]
    forward = {
        i
        for i, (r, _) in rows.items()
        if FRONT.search(" ".join(r["Description"].split()))
    }
    ids = census["train_front"]
    require(
        len(rows) == census["universe"]
        and len(forward) == census["front"]
        and len(set(ids)) == len(ids)
        and set(ids) <= forward
        and history["metadata_only"]
        and not history["skipped"],
        "census mismatch",
    )
    if project is not None:
        _reconcile(project, rows, census, history)
    readings = {i: public_front(rows[i][0]["Description"]) for i in ids}
    cards = []
    for i, reading in readings.items():
        row, row_sha = rows[i]
        cards.append(
            {
                "id": i,
                "raw_row_sha256": row_sha,
                "reading": reading,
                "registered": history["registered"][str(i)],
                "selected": history["selected"][str(i)],
                "label_review": _quantity_conflicts(row),
            }
        )
    priority = [c for c in cards if "cues" in c["reading"]]
    return {
        "namespace": "sceneeval500",
        "source_sha256": CSV_SHA,
        "receipt_sha256": [CENSUS_SHA, HISTORY_SHA],
        "campaigns_sha256": FAMILY_SHA if project is not None else None,
        "metadata_mode": "reconciled" if project is not None else "pinned_receipts",
        "selection_index": history["index_sha"],
        "files": history["files"],
        "universe": len(rows),
        "front": len(forward),
        "train": census["train"],
        "train_front": len(ids),
        "selected_rows": sum(c["selected"] for c in cards),
        "represented": sum(bool(c["selected"]) for c in cards),
        "priority": len(priority),
        "legacy_direct": sum(c["reading"]["legacy_direct"] for c in priority),
        "shared_floor_cues": sum(
            bool(c["reading"]["cues"]["shared_floor"]) for c in priority
        ),
        "label_flags": sum(bool(c["label_review"]) for c in cards),
        "text_digest": digest(readings),
        "cards": cards,
    }


def main() -> None:
    """Exclusive CPU-only audit, with the existing B receipt packager."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--receipts", type=Path)
    source.add_argument("--project", type=Path)
    args = parser.parse_args()
    require(re.fullmatch("[a-zA-Z0-9_-]{1,72}", args.tag), "invalid tag")
    target = ROOT / args.tag
    require(not target.with_suffix(".zip").exists(), "existing receipt")
    target.mkdir(parents=True, mode=0o700)
    start = time.monotonic()
    status = "incomplete"
    try:
        metadata = (
            args.receipts
            or args.project / "tmp/local_only/pi_evidence/20261215_joint_cd1886f"
        )
        write(
            target / "revision.json",
            {
                p.name: sha(p.read_bytes())
                for p in sorted(Path(__file__).parent.glob("*.py"))
            },
        )
        write(
            target / "sources.json",
            {
                "scope": "text_only",
                "assignment": False,
                "train": False,
                "model": False,
                "live": False,
                "tool_calls": 0,
                "scene_reads": 0,
                "namespace": "sceneeval500",
            },
        )
        report = survey(metadata, project=args.project)
        write(target / "checks.json", report)
        write(
            target / "accounting.json",
            {"scope": "this_text_audit_only", **daily({}, {})},
        )
        status = "text_only"
    finally:
        write(
            target / "outcome.json",
            {"status": status, "seconds": time.monotonic() - start},
        )
        verify(package(target))


if __name__ == "__main__":
    main()
