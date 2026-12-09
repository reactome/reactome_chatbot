#!/usr/bin/env python3
"""Fail when initdb/init.sql is missing a column chainlit can write.

The SQLAlchemy data layer builds its INSERT column list from every non-None key
of the dict it is handed. It has no whitelist, so a TypedDict key with no column
turns every read and write into `UndefinedColumn`. That happened when chainlit
went to 2.11 and init.sql stayed where it was.

The check reads chainlit's TypedDicts with ast rather than importing them: the
package pulls in telemetry and LLM dependencies, and this needs to run in the
same places `checks.sh` runs, including a bare checkout.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQL = ROOT / "initdb" / "init.sql"

# table -> (module inside chainlit, TypedDict, keys that are not columns)
#
# steps.feedback is read separately and written to its own table; threads.steps
# and threads.elements are nested payloads; users.display_name never reaches
# create_user, which inserts a fixed four columns.
TABLES: dict[str, tuple[str, str, set[str]]] = {
    "steps": ("step.py", "StepDict", {"feedback"}),
    "threads": ("types.py", "ThreadDict", {"steps", "elements"}),
    "elements": ("element.py", "ElementDict", set()),
    "users": ("user.py", "UserDict", {"display_name"}),
    "feedbacks": ("types.py", "FeedbackDict", set()),
}

CONSTRAINT_PREFIXES = ("FOREIGN", "PRIMARY", "UNIQUE", "CONSTRAINT", "CHECK")

CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?\"?(?P<name>\w+)\"?\s*\((?P<body>.*?)\)\s*;",
    re.IGNORECASE | re.DOTALL,
)
COLUMN_RE = re.compile(r'^\s*"?(?P<name>[A-Za-z_][A-Za-z0-9_]*)"?\s')


def parse_sql(sql: str) -> dict[str, set[str]]:
    """Map each CREATE TABLE in the file to the column names it declares."""
    tables: dict[str, set[str]] = {}
    for match in CREATE_TABLE_RE.finditer(sql):
        columns: set[str] = set()
        for line in match.group("body").splitlines():
            stripped = line.strip().rstrip(",")
            if not stripped or stripped.startswith(CONSTRAINT_PREFIXES):
                continue
            column = COLUMN_RE.match(stripped)
            if column:
                columns.add(column.group("name"))
        tables[match.group("name")] = columns
    return tables


def parse_typed_dict(path: Path, class_name: str) -> set[str]:
    """Collect annotated field names of one TypedDict without importing it."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                statement.target.id
                for statement in node.body
                if isinstance(statement, ast.AnnAssign)
                and isinstance(statement.target, ast.Name)
            }
    raise SystemExit(f"{class_name} not found in {path}")


def chainlit_dir() -> Path:
    spec = find_spec("chainlit")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit(
            "chainlit is not installed; run this inside the project environment"
        )
    return Path(next(iter(spec.submodule_search_locations)))


def missing_columns(sql: str, package: Path) -> dict[str, list[str]]:
    tables = parse_sql(sql)
    missing: dict[str, list[str]] = {}
    for table, (module, class_name, exclusions) in TABLES.items():
        if table not in tables:
            missing[table] = ["<table not found>"]
            continue
        keys = parse_typed_dict(package / module, class_name) - exclusions
        if absent := sorted(keys - tables[table]):
            missing[table] = absent
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sql", type=Path, default=DEFAULT_SQL)
    parser.add_argument("--chainlit-dir", type=Path, default=None)
    args = parser.parse_args()

    sql = args.sql.read_text(encoding="utf-8")
    package = args.chainlit_dir or chainlit_dir()
    missing = missing_columns(sql, package)

    if not missing:
        print(f"{args.sql}: all chainlit columns present")
        return 0

    print(f"{args.sql}: missing columns", file=sys.stderr)
    for table, columns in missing.items():
        print(f"  {table}: {', '.join(columns)}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
