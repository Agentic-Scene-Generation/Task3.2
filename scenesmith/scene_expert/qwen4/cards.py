"""Read PI planning cards and their original extended annotations without allocating."""

from pathlib import Path
import csv, io, json, argparse
from ..prospective_sources import verified_bytes
from ..group_census import row_sha256, SOURCE_SHA
from ..slow_memory.repair_index import preflight_semantics, candidates, first_pair
from .contract import require

CARDS_SHA = "43638d1c9c501989c4e1f2c13df0b8474c55bb450f1b031e5dc911ba8515cf29"
CSV_SHA = "ce1e7f0ca99144825ae8a1e7e246e890e9cc8b42b331be0dce12e38e8d2e3977"
NAMESPACE = "supplied_text_prompt_annotations210_20261030"


def unique_anchor(
    spec: dict, state: dict, movable: set, entrance: str | None = None
) -> tuple:
    """Never infer mobility from a name, or the entry door from a minimum count."""
    subject, opening = first_pair([candidates(spec, state)], "primary")
    require(
        subject in movable
        and (
            spec["semantics"]["primary"]["predicate"]["targets"]["category"] != "door"
            or entrance == opening
        ),
        "unverified mobility or incorrect entry",
    )
    return subject, opening


def inspect(cards: Path, annotations: Path) -> dict:
    """Return holds only. A PI planning card cannot grant a source split."""
    bundle = json.loads(verified_bytes(cards, CARDS_SHA))
    rows = list(
        csv.DictReader(
            io.StringIO(verified_bytes(annotations, CSV_SHA).decode("utf-8-sig"))
        )
    )
    require(
        len(rows) == 210
        and bundle["authorized"] is False
        and bundle["source"] == CSV_SHA
        and bundle["official"] == SOURCE_SHA
        and bundle["usage"] == "planning_only",
        "foreign cards",
    )
    report = []
    for card in bundle["cards"]:
        key = card["source_id"]
        (row,) = [r for r in rows if r["ID"] == key]
        suffix = card["added_public_text"]
        require(
            card["parent_namespace"] == NAMESPACE
            and card["parent_split"] == "train"
            and card["source_sha256"] == row_sha256(row)
            and card["new_split"] is None
            and card["authorized"] is False
            and card["training"] is False
            and card["exact_parent"] is (not suffix)
            and card["prompt"] == row["Description"] + (" " + suffix if suffix else "")
            and card["usage"] == "planning_only",
            "invalid card or modified source",
        )
        spec = card["partial_probe"]["audit"]
        preflight_semantics(spec, card["prompt"])
        report.append(
            dict(
                namespace=NAMESPACE,
                source_id=key,
                source_sha256=card["source_sha256"],
                family=card["source_family"],
                kind=card["kind"],
                new_split=None,
                hold={
                    "108": "historical_3045_no_geometry_reuse_unique_entry_and_movable_cart_unverified",
                    "172": "derived_child_family_pending_isolation",
                    "158": "quarantined_dining_T173",
                }[key],
                actual_pair=None,
                authorized=False,
            )
        )
    return dict(cards=report, card_sha256=CARDS_SHA, train_added=0, authorized=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cards", type=Path)
    p.add_argument("csv", type=Path)
    a = p.parse_args()
    print(json.dumps(inspect(a.cards, a.csv), sort_keys=True))
