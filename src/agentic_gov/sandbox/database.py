"""In-memory Database + IdGenerator for the sandbox (Phase 1 §8.4 / §8.5).

The IdGenerator is an implementation detail of `Database`; handlers never
touch it directly. IDs are allocated atomically in `Database.insert`, which
means failed business validations never consume the ID sequence — critical
for making `compare_spec` stable under RL trial-and-error rollouts.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from agentic_gov.schemas.sandbox import DbSnapshot

# table_name -> (primary-key field, ID prefix).
# Tables not listed here must ship the PK value in the row passed to insert().
TABLE_ID_FIELDS: dict[str, tuple[str, str]] = {
    "withdrawal_applications": ("application_id", "APP"),
    "prepayment_applications": ("application_id", "PPA"),
}


class IdGenerator:
    """Seeded, deterministic, monotonic ID allocator.

    Only `Database` may call `next()`. Same `seed` (task_id) + same sequence
    of successful inserts -> same IDs. Nothing more, nothing less.
    """

    def __init__(self, seed: str) -> None:
        self._seed = seed
        self._counters: dict[str, int] = {}

    @property
    def seed(self) -> str:
        return self._seed

    def next(self, prefix: str) -> str:
        self._counters[prefix] = self._counters.get(prefix, 0) + 1
        return f"{prefix}_{self._counters[prefix]:05d}"

    def peek(self, prefix: str) -> int:
        return self._counters.get(prefix, 0)


class Database:
    """Tiny dict-backed DB used by sandbox handlers.

    All rows returned from reads are deep-copied; handlers cannot mutate the
    store through a stolen reference. All writes go through `insert` / `update`
    and are recorded in `change_log`.
    """

    def __init__(self, initial_state: DbSnapshot, id_generator: IdGenerator) -> None:
        self._tables: dict[str, list[dict[str, Any]]] = copy.deepcopy(initial_state.tables)
        self._id_gen = id_generator
        self._change_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ reads
    def get(self, table: str, **where: Any) -> list[dict[str, Any]]:
        rows = self._tables.get(table, [])
        if not where:
            return [copy.deepcopy(r) for r in rows]
        matched = [r for r in rows if all(r.get(k) == v for k, v in where.items())]
        return [copy.deepcopy(r) for r in matched]

    def find_one(self, table: str, **where: Any) -> dict[str, Any] | None:
        rows = self.get(table, **where)
        return rows[0] if rows else None

    def get_runtime_policy(self, name: str, default: Any = None) -> Any:
        row = self.find_one("runtime_policy", name=name)
        if row is None:
            return default
        return row.get("value", default)

    def find_delegate_authorization(
        self, *, actor_id: str, principal_id: str, operation: str
    ) -> dict[str, Any] | None:
        """Return the exact deterministic actor-principal-operation authorization.

        ``delegate_authorizations`` is an optional, read-only fixture table.
        A missing exact tuple deliberately remains distinguishable from identity
        verification: callers must verify the actor separately before checking
        this relation.
        """
        return self.find_one(
            "delegate_authorizations",
            actor_id=actor_id,
            principal_id=principal_id,
            operation=operation,
        )

    # ----------------------------------------------------------------- writes
    def insert(self, table: str, row: dict[str, Any]) -> dict[str, Any]:
        """Insert a row. ID is generated atomically for tables with auto-PKs.

        Raises ValueError (a bug signal) if the caller supplies the PK for an
        auto-PK table — that would bypass the IdGenerator contract in §8.4.
        """
        self._tables.setdefault(table, [])
        new_row = dict(row)
        if table in TABLE_ID_FIELDS:
            id_field, prefix = TABLE_ID_FIELDS[table]
            if id_field in new_row:
                raise ValueError(
                    f"Handler supplied primary key {id_field!r} for table {table!r}; "
                    "Database.insert allocates IDs atomically and forbids this."
                )
            new_row[id_field] = self._id_gen.next(prefix)
        self._tables[table].append(new_row)
        self._change_log.append({"op": "insert", "table": table, "row": copy.deepcopy(new_row)})
        return copy.deepcopy(new_row)

    def update(self, table: str, where: Mapping[str, Any], **fields: Any) -> int:
        """Update rows matching `where`. Returns number of rows mutated."""
        rows = self._tables.get(table, [])
        updated = 0
        for row in rows:
            if all(row.get(k) == v for k, v in where.items()):
                row.update(fields)
                updated += 1
                self._change_log.append(
                    {
                        "op": "update",
                        "table": table,
                        "where": dict(where),
                        "set": dict(fields),
                    }
                )
        return updated

    # -------------------------------------------------------------- snapshots
    def snapshot(self) -> DbSnapshot:
        return DbSnapshot(tables=copy.deepcopy(self._tables))

    @property
    def change_log(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(entry) for entry in self._change_log]
