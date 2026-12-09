"""Tests for bin/check_schema.py, the guard against chainlit schema drift."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "check_schema", ROOT / "bin" / "check_schema.py"
)
assert SPEC is not None
assert SPEC.loader is not None
check_schema = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_schema)


def test_repo_schema_matches_chainlit() -> None:
    sql = (ROOT / "initdb" / "init.sql").read_text(encoding="utf-8")
    assert check_schema.missing_columns(sql, check_schema.chainlit_dir()) == {}


def test_missing_column_is_reported() -> None:
    sql = (
        (ROOT / "initdb" / "init.sql")
        .read_text(encoding="utf-8")
        .replace(',\n    "icon" TEXT', "")
    )
    missing = check_schema.missing_columns(sql, check_schema.chainlit_dir())
    assert missing == {"steps": ["icon"]}


def test_constraints_are_not_read_as_columns() -> None:
    sql = """
    CREATE TABLE feedbacks (
        "id" UUID PRIMARY KEY,
        "forId" UUID NOT NULL,
        "threadId" UUID NOT NULL,
        "value" INT NOT NULL,
        "comment" TEXT,
        FOREIGN KEY ("threadId") REFERENCES threads("id")
    );
    """
    columns = check_schema.parse_sql(sql)["feedbacks"]
    assert columns == {"id", "forId", "threadId", "value", "comment"}
