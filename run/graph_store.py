from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from ontology import clean_text
from settings import PATHS


class GraphStore:
    ROLE_CONCEPT_RELATIONS = {
        "RoleCategory": "ROLE_BELONGS_TO_CATEGORY",
        "RoleSubtype": "ROLE_BELONGS_TO_SUBTYPE",
        "CharacterType": "ROLE_HAS_CHARACTER_TYPE",
    }

    def __init__(self, path=None):
        self.path = Path(path or PATHS["graph_db"]).resolve()

    def connect(self):
        connection = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    def fts_records(self, query: str, limit: int = 80) -> list[dict]:
        tokens = [token for token in re_split(query) if token]
        if not tokens:
            return []
        expression = " OR ".join(f'"{token.replace(chr(34), "")}"' for token in tokens[:20])
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT r.*, bm25(record_fts) AS rank FROM record_fts "
                "JOIN records r ON r.image_id=record_fts.image_id "
                "WHERE record_fts MATCH ? ORDER BY rank LIMIT ?",
                (expression, max(1, min(limit, 200))),
            ).fetchall()
        return [self._record(row, score=1.0 / (1.0 + abs(row["rank"]))) for row in rows]

    def records(self, where: dict | None = None, limit: int = 200) -> list[dict]:
        where = where or {}
        clauses = []
        params = []
        for field in ("role", "opera", "role_id", "appearance_id", "image_id"):
            if where.get(field):
                clauses.append(f"{field}=?")
                params.append(where[field])
        sql = "SELECT * FROM records"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " LIMIT ?"
        params.append(max(1, min(limit, 2000)))
        with closing(self.connect()) as db:
            rows = db.execute(sql, params).fetchall()
        return [self._record(row) for row in rows]

    def related_role_records(self, anchor_role_ids: list[str], limit: int = 800) -> list[dict]:
        anchor_role_ids = sorted({item for item in anchor_role_ids if item})
        if not anchor_role_ids:
            return []
        marks = ",".join("?" for _ in anchor_role_ids)
        relation_types = tuple(self.ROLE_CONCEPT_RELATIONS.values())
        relation_marks = ",".join("?" for _ in relation_types)
        with closing(self.connect()) as db:
            shared_rows = db.execute(
                f"""
                SELECT DISTINCT anchor.source AS anchor_role_id,
                       related.source AS related_role_id,
                       concept.type AS entity_type, concept.name AS entity_name,
                       anchor.type AS relation_type
                FROM edges anchor
                JOIN nodes concept ON concept.id=anchor.target
                JOIN edges related ON related.target=anchor.target AND related.type=anchor.type
                WHERE anchor.source IN ({marks})
                  AND anchor.type IN ({relation_marks})
                  AND related.source NOT IN ({marks})
                """,
                [*anchor_role_ids, *relation_types, *anchor_role_ids],
            ).fetchall()
            grouped: dict[str, list[dict]] = defaultdict(list)
            anchors: dict[str, set[str]] = defaultdict(set)
            for row in shared_rows:
                grouped[row["related_role_id"]].append(
                    {
                        "type": row["entity_type"],
                        "name": row["entity_name"],
                        "relation": row["relation_type"],
                    }
                )
                anchors[row["related_role_id"]].add(row["anchor_role_id"])
            if not grouped:
                return []
            role_ids = sorted(grouped)
            role_marks = ",".join("?" for _ in role_ids)
            rows = db.execute(
                f"SELECT * FROM records WHERE role_id IN ({role_marks}) LIMIT ?",
                [*role_ids, max(1, min(limit, 2000))],
            ).fetchall()
        result = []
        for row in rows:
            record = self._record(row)
            role_id = record["role_id"]
            shared = sorted(grouped[role_id], key=lambda item: (item["type"], item["name"]))
            record["graph_relation"] = {
                "kind": "shared_role_entities",
                "anchor_role_ids": sorted(anchors[role_id]),
                "shared_entities": shared,
            }
            result.append(record)
        return result

    def concept_role_records(self, concepts: dict[str, list[str]], limit: int = 800) -> list[dict]:
        requested = [
            (node_type, name, self.ROLE_CONCEPT_RELATIONS[node_type])
            for node_type, names in concepts.items()
            if node_type in self.ROLE_CONCEPT_RELATIONS
            for name in names
            if clean_text(name)
        ]
        if not requested:
            return []
        conditions = " OR ".join("(n.type=? AND n.name=? AND e.type=?)" for _ in requested)
        params = [value for item in requested for value in item]
        with closing(self.connect()) as db:
            matches = db.execute(
                f"SELECT DISTINCT e.source AS role_id, n.type, n.name, e.type AS relation_type "
                f"FROM edges e JOIN nodes n ON n.id=e.target WHERE {conditions}",
                params,
            ).fetchall()
            grouped: dict[str, list[dict]] = defaultdict(list)
            for row in matches:
                grouped[row["role_id"]].append(
                    {
                        "type": row["type"],
                        "name": row["name"],
                        "relation": row["relation_type"],
                    }
                )
            if not grouped:
                return []
            role_ids = sorted(grouped)
            marks = ",".join("?" for _ in role_ids)
            rows = db.execute(
                f"SELECT * FROM records WHERE role_id IN ({marks}) LIMIT ?",
                [*role_ids, max(1, min(limit, 2000))],
            ).fetchall()
        result = []
        for row in rows:
            record = self._record(row)
            record["graph_relation"] = {
                "kind": "query_concepts",
                "anchor_role_ids": [],
                "shared_entities": sorted(
                    grouped[record["role_id"]], key=lambda item: (item["type"], item["name"])
                ),
            }
            result.append(record)
        return result

    @staticmethod
    def _record(row, score: float | None = None):
        result = {
            "image_id": row["image_id"],
            "json_path": row["json_path"],
            "image_path": row["image_path"],
            "head_path": row["head_path"],
            "clothing_path": row["clothing_path"],
            "role_id": row["role_id"],
            "appearance_id": row["appearance_id"],
            "opera": row["opera"],
            "role": row["role"],
            "metadata": json.loads(row["metadata_json"]),
        }
        if score is not None:
            result["fts_score"] = score
        return result


def re_split(text: str) -> list[str]:
    import re

    return re.findall(r"[\w\u4e00-\u9fff]+", clean_text(text))
