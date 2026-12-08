from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from chemistry import ChemistryInputError, equation_is_balanced


PROJECT_ROOT = Path(__file__).parent
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "chemistry.sqlite"
DEFAULT_SEED = PROJECT_ROOT / "data" / "seed_data.json"

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    organization TEXT NOT NULL,
    url TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'reference'
);
CREATE TABLE IF NOT EXISTS elements (
    symbol TEXT PRIMARY KEY,
    atomic_number INTEGER NOT NULL UNIQUE,
    name TEXT NOT NULL,
    group_number INTEGER NOT NULL,
    period INTEGER NOT NULL,
    block TEXT NOT NULL,
    category TEXT NOT NULL,
    atomic_mass TEXT,
    electron_configuration TEXT,
    oxidation_states TEXT,
    physical_state TEXT,
    appearance TEXT,
    periodicity_note TEXT NOT NULL DEFAULT '',
    everyday_uses TEXT NOT NULL DEFAULT '',
    general_note TEXT NOT NULL DEFAULT '',
    source_ids TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS reactions (
    reaction_id TEXT PRIMARY KEY,
    element_symbol TEXT NOT NULL REFERENCES elements(symbol),
    category TEXT NOT NULL,
    reagent TEXT NOT NULL,
    concentration TEXT NOT NULL DEFAULT 'not specified',
    condition TEXT NOT NULL DEFAULT 'ordinary conditions',
    equation TEXT NOT NULL,
    explanation TEXT NOT NULL,
    observation TEXT NOT NULL DEFAULT '',
    source_ids TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS notes (
    note_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    group_number INTEGER,
    source_ids TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS reactions_group_category
    ON reactions(category, element_symbol);
CREATE INDEX IF NOT EXISTS notes_category ON notes(category);
"""


def _json_text(value: Any) -> str:
    return json.dumps(value if value is not None else [], ensure_ascii=False)


def _insert_many(
    connection: sqlite3.Connection,
    table: str,
    records: Iterable[Dict[str, Any]],
    columns: List[str],
) -> None:
    placeholders = ", ".join("?" for _ in columns)
    column_sql = ", ".join(columns)
    sql = f"INSERT OR REPLACE INTO {table} ({column_sql}) VALUES ({placeholders})"
    json_columns = {"source_ids", "oxidation_states"}
    for record in records:
        values = [
            _json_text(record.get(column))
            if column in json_columns
            else record.get(column)
            for column in columns
        ]
        connection.execute(sql, values)


def initialize_database(
    database_path: Path = DEFAULT_DATABASE,
    seed_path: Path = DEFAULT_SEED,
) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    seed = {"sources": [], "elements": [], "reactions": [], "notes": []}
    if seed_path.exists():
        seed = json.loads(seed_path.read_text(encoding="utf-8"))
    known_source_ids = {
        source["source_id"] for source in seed.get("sources", [])
    }
    for collection in ("elements", "reactions", "notes"):
        for record in seed.get(collection, []):
            unknown_sources = set(record.get("source_ids", [])) - known_source_ids
            if unknown_sources:
                raise ValueError(
                    f"{collection[:-1].title()} record "
                    f"{record.get('symbol', record.get('reaction_id', record.get('note_id', '?')))} "
                    f"references unknown source(s): {', '.join(sorted(unknown_sources))}."
                )
    for reaction in seed.get("reactions", []):
        try:
            is_balanced = equation_is_balanced(reaction["equation"])
        except ChemistryInputError as error:
            raise ValueError(
                f"Invalid equation in reaction record {reaction.get('reaction_id', '?')}: "
                f"{error}"
            ) from error
        if not is_balanced:
            raise ValueError(
                f"Reaction record {reaction.get('reaction_id', '?')} is not balanced."
            )

    with closing(sqlite3.connect(database_path)) as connection:
        with connection:
            connection.executescript(SCHEMA)
            _insert_many(
                connection,
                "sources",
                seed.get("sources", []),
                ["source_id", "title", "organization", "url", "source_type"],
            )
            _insert_many(
                connection,
                "elements",
                seed.get("elements", []),
                [
                    "symbol",
                    "atomic_number",
                    "name",
                    "group_number",
                    "period",
                    "block",
                    "category",
                    "atomic_mass",
                    "electron_configuration",
                    "oxidation_states",
                    "physical_state",
                    "appearance",
                    "periodicity_note",
                    "everyday_uses",
                    "general_note",
                    "source_ids",
                ],
            )
            _insert_many(
                connection,
                "reactions",
                seed.get("reactions", []),
                [
                    "reaction_id",
                    "element_symbol",
                    "category",
                    "reagent",
                    "concentration",
                    "condition",
                    "equation",
                    "explanation",
                    "observation",
                    "source_ids",
                ],
            )
            _insert_many(
                connection,
                "notes",
                seed.get("notes", []),
                ["note_id", "category", "title", "content", "group_number", "source_ids"],
            )


def _decode_list_fields(record: Dict[str, Any]) -> Dict[str, Any]:
    for field in ("source_ids", "oxidation_states"):
        if field in record and isinstance(record[field], str):
            record[field] = json.loads(record[field])
    return record


def query_records(
    query: str,
    parameters: tuple = (),
    database_path: Path = DEFAULT_DATABASE,
) -> List[Dict[str, Any]]:
    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(query, parameters).fetchall()
    return [_decode_list_fields(dict(row)) for row in rows]


def get_elements(database_path: Path = DEFAULT_DATABASE) -> List[Dict[str, Any]]:
    return query_records(
        "SELECT * FROM elements ORDER BY group_number, period, atomic_number",
        database_path=database_path,
    )


def get_element(
    symbol: str, database_path: Path = DEFAULT_DATABASE
) -> Optional[Dict[str, Any]]:
    rows = query_records(
        "SELECT * FROM elements WHERE symbol = ?",
        (symbol,),
        database_path,
    )
    return rows[0] if rows else None


def get_reactions(
    element_symbol: Optional[str] = None,
    category: Optional[str] = None,
    database_path: Path = DEFAULT_DATABASE,
) -> List[Dict[str, Any]]:
    conditions = []
    parameters = []
    if element_symbol:
        conditions.append("element_symbol = ?")
        parameters.append(element_symbol)
    if category:
        conditions.append("category = ?")
        parameters.append(category)
    where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""
    return query_records(
        f"SELECT * FROM reactions{where_clause} ORDER BY element_symbol, category",
        tuple(parameters),
        database_path,
    )


def get_notes(
    category: Optional[str] = None, database_path: Path = DEFAULT_DATABASE
) -> List[Dict[str, Any]]:
    if category:
        return query_records(
            "SELECT * FROM notes WHERE category = ? ORDER BY title",
            (category,),
            database_path,
        )
    return query_records("SELECT * FROM notes ORDER BY category, title", database_path=database_path)


def get_sources(
    source_ids: Iterable[str], database_path: Path = DEFAULT_DATABASE
) -> List[Dict[str, Any]]:
    ids = list(dict.fromkeys(source_ids))
    if not ids:
        return []
    placeholders = ", ".join("?" for _ in ids)
    return query_records(
        f"SELECT * FROM sources WHERE source_id IN ({placeholders}) ORDER BY title",
        tuple(ids),
        database_path,
    )
