"""Load applications from CSV.

Expected columns (header required):
    applicant_id, position_id, selected, group

`selected` is parsed as truthy: 1/true/yes/selected/hired -> True.
`group` may be empty (applicant did not provide demographic data).
"""

from __future__ import annotations

import csv
from typing import Iterator

from monoaudit.audit.report import Application

_TRUE = {"1", "true", "yes", "y", "selected", "hired", "pass", "advance"}


def _as_bool(value: str) -> bool:
    return value.strip().lower() in _TRUE


def load_applications_csv(path: str) -> list[Application]:
    apps: list[Application] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"applicant_id", "position_id", "selected"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")
        for row in reader:
            group = (row.get("group") or "").strip() or None
            apps.append(Application(
                applicant_id=row["applicant_id"].strip(),
                position_id=row["position_id"].strip(),
                selected=_as_bool(row["selected"]),
                group=group,
            ))
    return apps


def iter_applications_csv(path: str) -> Iterator[Application]:
    """Streaming variant for large files."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            group = (row.get("group") or "").strip() or None
            yield Application(
                applicant_id=row["applicant_id"].strip(),
                position_id=row["position_id"].strip(),
                selected=_as_bool(row["selected"]),
                group=group,
            )
