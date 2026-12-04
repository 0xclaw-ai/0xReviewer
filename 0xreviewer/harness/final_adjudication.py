"""Validate a distinct-human Final-151 A/B adjudication and build its scoring table."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

from ..bench.annotation import (
    ANNOTATION_COLUMNS,
    _project_rows,
    _render_row,
    compute_iaa,
    load_completed_annotations,
)
from ..bench.real_labeled import (
    _explicit_cem_type,
    _explicit_disclosure,
    _is_separator,
    _split_markdown_row,
    _verdict,
)
from ..schema import Verdict


SCHEMA_VERSION = "final-151-human-adjudication-v1"
DEFAULT_FORMATTER_ID = "codex-third-adjudicator"


def build_adjudicated_reference(
    *,
    rater_a_path: str | Path,
    rater_b_path: str | Path,
    adjudication_path: str | Path,
    normalized_adjudication_path: str | Path,
    labels_out_path: str | Path,
    receipt_path: str | Path,
    adjudicator_id: str,
    human_provenance_confirmed: bool,
    expected_rows: int = 151,
) -> dict[str, Any]:
    """Validate the adjudication and emit a deterministic human-adjudicated label table."""

    human_id = adjudicator_id.strip()
    if not human_provenance_confirmed:
        raise ValueError("a distinct human must explicitly confirm the adjudication")
    if not human_id or human_id == DEFAULT_FORMATTER_ID or "codex" in human_id.lower():
        raise ValueError("adjudicator_id must identify the distinct human, not the formatter")

    rater_a = Path(rater_a_path)
    rater_b = Path(rater_b_path)
    source_adjudication = Path(adjudication_path)
    labels_out = Path(labels_out_path)
    normalized_out = Path(normalized_adjudication_path)
    receipt_out = Path(receipt_path)

    labels_a = load_completed_annotations(rater_a)
    labels_b = load_completed_annotations(rater_b)
    if len(labels_a) != expected_rows or len(labels_b) != expected_rows:
        raise ValueError(f"A and B must each contain exactly {expected_rows} claims")
    by_a = {label.claim_id: label for label in labels_a}
    by_b = {label.claim_id: label for label in labels_b}
    if set(by_a) != set(by_b):
        raise ValueError("A and B do not contain the same claim IDs")
    annotator_a = _single_annotator(labels_a)
    annotator_b = _single_annotator(labels_b)
    if len({annotator_a, annotator_b, human_id}) != 3:
        raise ValueError("A, B, and the adjudicator must have three distinct identities")

    source_text = source_adjudication.read_text(encoding="utf-8")
    normalized_text = source_text.replace(DEFAULT_FORMATTER_ID, human_id)
    if DEFAULT_FORMATTER_ID in normalized_text:
        raise ValueError("formatter adjudicator ID remains after normalization")
    rows = _adjudication_rows(normalized_text)
    if len(rows) != expected_rows:
        raise ValueError(f"adjudication must contain exactly {expected_rows} rows")
    if {row[10].strip() for row in rows} != {human_id}:
        raise ValueError("every adjudication row must carry the confirmed human adjudicator ID")

    adjudicated: dict[str, tuple[str, str, str, str]] = {}
    agreement_rows = 0
    conflict_rows = 0
    conflict_resolution_counts: Counter[str] = Counter()
    final_counts: Counter[str] = Counter()
    for row in rows:
        claim_id = f"real-labeled-{int(row[0]):03d}-c0"
        if claim_id in adjudicated:
            raise ValueError(f"duplicate adjudication row for {claim_id}")
        if claim_id not in by_a or claim_id not in by_b:
            raise ValueError(f"unknown adjudication claim: {claim_id}")
        _require_displayed_label(row[5], by_a[claim_id], claim_id, "A")
        _require_displayed_label(row[6], by_b[claim_id], claim_id, "B")

        final_verdict = _verdict(row[7])
        disclosure = row[8].strip()
        cem_type = row[9].strip()
        if final_verdict is Verdict.CEM:
            _explicit_disclosure(final_verdict, disclosure)
            _explicit_cem_type(final_verdict, cem_type)
        elif disclosure or cem_type:
            raise ValueError(f"{claim_id}: non-CEM adjudication has CEM-only fields")
        notes = row[11].strip()
        if not notes or not all(
            token in notes for token in ("evidence=", "observation=", "rationale=")
        ):
            raise ValueError(f"{claim_id}: adjudication rationale is incomplete")

        verdict_a = by_a[claim_id].verdict
        verdict_b = by_b[claim_id].verdict
        if verdict_a is verdict_b:
            agreement_rows += 1
            if final_verdict is not verdict_a:
                raise ValueError(f"{claim_id}: adjudication changed an A/B agreement row")
        else:
            conflict_rows += 1
            if final_verdict is verdict_a:
                conflict_resolution_counts["rater_a"] += 1
            elif final_verdict is verdict_b:
                conflict_resolution_counts["rater_b"] += 1
            else:
                conflict_resolution_counts["new_verdict"] += 1
        final_counts[final_verdict.value] += 1
        adjudicated[claim_id] = (row[7].strip(), disclosure, cem_type, notes)

    if set(adjudicated) != set(by_a):
        raise ValueError("adjudication does not cover the complete A/B claim universe")

    header, source_rows = _project_rows(rater_b.read_text(encoding="utf-8"))
    if any(column not in header for column in ANNOTATION_COLUMNS):
        raise ValueError("rater-B table is missing annotation columns")
    output_lines = [
        "# Final-151 distinct-human adjudicated scoring reference",
        "",
        (
            "> Two independent human annotations were resolved by the distinct human "
            f"`{human_id}`; the adjudicator saw A/B by design."
        ),
        "",
        _render_row(header),
        _render_row(["---"] * len(header)),
    ]
    for row in source_rows:
        claim_id = f"real-labeled-{int(row[header[0]]):03d}-c0"
        verdict, disclosure, cem_type, notes = adjudicated[claim_id]
        rendered = dict(row)
        rendered["human_verdict"] = verdict
        rendered["human_disclosure"] = disclosure
        rendered["cem_type"] = cem_type
        rendered["annotator_id"] = human_id
        rendered["annotation_notes"] = notes
        output_lines.append(_render_row(rendered.get(column, "") for column in header))
    labels_text = "\n".join(output_lines) + "\n"

    normalized_out.parent.mkdir(parents=True, exist_ok=True)
    labels_out.parent.mkdir(parents=True, exist_ok=True)
    receipt_out.parent.mkdir(parents=True, exist_ok=True)
    normalized_out.write_text(normalized_text, encoding="utf-8", newline="\n")
    labels_out.write_text(labels_text, encoding="utf-8", newline="\n")

    iaa = compute_iaa((rater_a, rater_b))
    verdict_agreement = next(
        item.score
        for item in iaa.metrics
        if item.metric == "percent_agreement" and item.field == "verdict"
    )
    verdict_kappa = next(
        item.score
        for item in iaa.metrics
        if item.metric == "cohen_kappa" and item.field == "verdict"
    )
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "passed": True,
        "human_provenance_confirmed": True,
        "formal_gold_ready_for_source_audit": True,
        "source_annotator_ids": [annotator_a, annotator_b],
        "adjudicator_id": human_id,
        "row_count": len(adjudicated),
        "agreement_rows": agreement_rows,
        "conflict_rows": conflict_rows,
        "conflict_resolution_counts": dict(sorted(conflict_resolution_counts.items())),
        "final_verdict_counts": dict(sorted(final_counts.items())),
        "verdict_percent_agreement": verdict_agreement,
        "verdict_cohen_kappa": verdict_kappa,
        "rater_a_sha256": _sha256(rater_a),
        "rater_b_sha256": _sha256(rater_b),
        "input_adjudication_sha256": _sha256(source_adjudication),
        "normalized_adjudication_sha256": _sha256(normalized_out),
        "adjudicated_labels_sha256": _sha256(labels_out),
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    receipt_out.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return receipt


def validate_adjudicated_scoring_inputs(
    *,
    labels_path: str | Path,
    adjudication_receipt_path: str | Path,
    ground_truth_audit_path: str | Path,
) -> dict[str, Any]:
    """Require matching human-adjudication and strict source-audit receipts."""

    labels_hash = _sha256(labels_path)
    receipt_path = Path(adjudication_receipt_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    audit = json.loads(Path(ground_truth_audit_path).read_text(encoding="utf-8"))
    expected_receipt_hash = _canonical_sha256(
        {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    )
    if receipt.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported Final-151 adjudication receipt")
    if receipt.get("receipt_sha256") != expected_receipt_hash:
        raise ValueError("Final-151 adjudication receipt digest is invalid")
    if not receipt.get("passed") or not receipt.get("human_provenance_confirmed"):
        raise ValueError("Final-151 adjudication did not pass human-provenance validation")
    if receipt.get("adjudicated_labels_sha256") != labels_hash:
        raise ValueError("adjudicated labels do not match the adjudication receipt")
    if not audit.get("passed") or audit.get("issues") or not audit.get("formal_gold"):
        raise ValueError("adjudicated labels did not pass the strict frozen-source audit")
    if audit.get("labels_sha256") != labels_hash:
        raise ValueError("source audit does not bind the adjudicated labels")
    return {"adjudication": receipt, "source_audit": audit}


def _adjudication_rows(text: str) -> list[list[str]]:
    table = [
        _split_markdown_row(line) for line in text.splitlines() if line.startswith("|")
    ]
    if len(table) < 3:
        raise ValueError("adjudication markdown table is missing")
    width = len(table[0])
    if width != 12:
        raise ValueError(f"adjudication table must have 12 columns, found {width}")
    rows = [cells for cells in table[1:] if not _is_separator(cells)]
    if any(len(cells) != width for cells in rows):
        raise ValueError("adjudication table contains a malformed row")
    return rows


def _require_displayed_label(raw: str, expected: Any, claim_id: str, side: str) -> None:
    fields = [value.strip() for value in raw.split("/")]
    if _verdict(fields[0]) is not expected.verdict:
        raise ValueError(f"{claim_id}: displayed rater-{side} verdict does not match source")
    if expected.verdict is Verdict.CEM:
        if len(fields) != 3:
            raise ValueError(f"{claim_id}: displayed rater-{side} CEM fields are incomplete")
        if _explicit_disclosure(expected.verdict, fields[1]) is not expected.disclosure:
            raise ValueError(f"{claim_id}: displayed rater-{side} disclosure does not match")
        if _explicit_cem_type(expected.verdict, fields[2]) is not expected.cem_type:
            raise ValueError(f"{claim_id}: displayed rater-{side} CEM type does not match")
    elif len(fields) != 1:
        raise ValueError(f"{claim_id}: displayed rater-{side} has unexpected CEM fields")


def _single_annotator(labels: list[Any]) -> str:
    annotators = {label.annotator_id for label in labels}
    if None in annotators or len(annotators) != 1:
        raise ValueError("each source table must contain one non-empty annotator ID")
    value = next(iter(annotators))
    assert value is not None
    return value


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rater-a", required=True)
    parser.add_argument("--rater-b", required=True)
    parser.add_argument("--adjudication", required=True)
    parser.add_argument("--normalized-adjudication", required=True)
    parser.add_argument("--labels-out", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--adjudicator-id", required=True)
    parser.add_argument("--human-provenance-confirmed", action="store_true")
    args = parser.parse_args(argv)
    receipt = build_adjudicated_reference(
        rater_a_path=args.rater_a,
        rater_b_path=args.rater_b,
        adjudication_path=args.adjudication,
        normalized_adjudication_path=args.normalized_adjudication,
        labels_out_path=args.labels_out,
        receipt_path=args.receipt,
        adjudicator_id=args.adjudicator_id,
        human_provenance_confirmed=args.human_provenance_confirmed,
    )
    print(json.dumps({"status": "completed", "receipt_sha256": receipt["receipt_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
