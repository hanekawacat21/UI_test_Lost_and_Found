"""SQLite storage for reports. Standard library only.

    python db.py          # create lostfound.db and import data/reports.csv
"""
import csv
import sqlite3
from datetime import date
from pathlib import Path

from src.models import Report

BASE = Path(__file__).parent
DB_PATH = BASE / "lostfound.db"
DOMAINS = ("electronics", "containers", "ids", "unknown")
PREFIX = {"lost": "L", "found": "F"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id     TEXT PRIMARY KEY,
    role   TEXT NOT NULL CHECK (role IN ('lost', 'found')),
    domain TEXT NOT NULL,
    date   TEXT NOT NULL,
    zone   TEXT NOT NULL,
    text   TEXT NOT NULL
);
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)


def validate(domain: str, date_str: str, zone: str, text: str) -> tuple:
    """Return cleaned (domain, date, zone, text) or raise ValueError."""
    domain, date_str = domain.strip().lower(), date_str.strip()
    zone, text = zone.strip().lower().replace(" ", "_"), text.strip()
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}, got {domain!r}")
    try:
        date.fromisoformat(date_str)
    except ValueError:
        raise ValueError(f"date must be YYYY-MM-DD, got {date_str!r}")
    if not zone:
        raise ValueError("zone is empty")
    if not text:
        raise ValueError("text is empty")
    return domain, date_str, zone, text


def role_of(report_id: str) -> str:
    return "lost" if report_id.startswith("L") else "found"


def next_id(conn: sqlite3.Connection, role: str) -> str:
    p = PREFIX[role]
    row = conn.execute(
        "SELECT MAX(CAST(SUBSTR(id, 2) AS INTEGER)) FROM reports WHERE role = ?", (role,)
    ).fetchone()
    return f"{p}{(row[0] or 0) + 1:03d}"


def add_report(role: str, domain: str, date_str: str, zone: str, text: str) -> str:
    """Validate and insert one report with an auto-generated ID. Returns the ID."""
    domain, date_str, zone, text = validate(domain, date_str, zone, text)
    with connect() as conn:
        new_id = next_id(conn, role)
        conn.execute(
            "INSERT INTO reports (id, role, domain, date, zone, text) VALUES (?,?,?,?,?,?)",
            (new_id, role, domain, date_str, zone, text),
        )
    return new_id


def import_csv(path) -> tuple:
    """Import rows from a reports CSV. Returns (inserted_count, [rejection messages])."""
    inserted, rejected = 0, []
    with open(path, newline="", encoding="utf-8") as f, connect() as conn:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            rid = row.get("id", "")
            if not rid or rid[0] not in "LF":
                rejected.append(f"line {line_no}: id must start with L or F ({rid!r})")
                continue
            try:
                domain, date_str, zone, text = validate(
                    row.get("domain", ""), row.get("date", ""),
                    row.get("zone", ""), row.get("text", ""))
            except ValueError as err:
                rejected.append(f"line {line_no} ({rid}): {err}")
                continue
            if conn.execute("SELECT 1 FROM reports WHERE id = ?", (rid,)).fetchone():
                rejected.append(f"line {line_no} ({rid}): duplicate id, skipped")
                continue
            conn.execute(
                "INSERT INTO reports (id, role, domain, date, zone, text) VALUES (?,?,?,?,?,?)",
                (rid, role_of(rid), domain, date_str, zone, text))
            inserted += 1
    return inserted, rejected


def load_reports() -> tuple:
    """Return (lost_reports, found_reports) as Report objects, ordered by id."""
    with connect() as conn:
        rows = conn.execute("SELECT * FROM reports ORDER BY id").fetchall()
    make = lambda r: Report(id=r["id"], domain=r["domain"],
                            date=date.fromisoformat(r["date"]), zone=r["zone"], text=r["text"])
    return ([make(r) for r in rows if r["role"] == "lost"],
            [make(r) for r in rows if r["role"] == "found"])


if __name__ == "__main__":
    init_db()
    n, bad = import_csv(BASE / "data" / "reports.csv")
    print(f"Imported {n} reports into {DB_PATH.name}")
    for msg in bad[:5]:
        print("  rejected:", msg)
    if len(bad) > 5:
        print(f"  ... and {len(bad) - 5} more")