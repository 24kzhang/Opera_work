from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from build_kg import build_kg, write_json
from ontology import (
    EDGE_TYPES,
    NODE_TYPES,
    ONTOLOGY_VERSION,
    appearance_id,
    as_unique_list,
    clean_text,
    normalize_opera,
    role_id,
    stable_id,
)
from settings import PATHS


BUILD_VERSION = "opera-kg2-graph-v1"
TEXT_FIELDS = (
    "genre", "role", "opera", "description", "clothing", "headwear", "face", "action",
    "props", "profession", "scene_description", "character_type",
    "character_type_normalized", "props_normalized", "similarity_tags",
    "key_visual_features", "朝代",
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sig(path: Path) -> str:
    stat = path.stat()
    payload = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    return hashlib.sha256(payload.encode()).hexdigest()


def _node_id(node_type: str, value: Any) -> str:
    return stable_id(node_type, value)


def _values(value: Any) -> list[str]:
    if isinstance(value, list):
        return [clean_text(item) for item in value if clean_text(item)]
    text = clean_text(value)
    return [text] if text and text != "无" else []


class GraphBuilder:
    def __init__(self, dataset_root: Path, db_path: Path, export_path: Path):
        self.dataset_root = dataset_root.resolve()
        self.db_path = db_path.resolve()
        self.export_path = export_path.resolve()
        self.nodes: dict[str, dict] = {}
        self.edges: dict[tuple[str, str, str], dict] = {}
        self.records: list[dict] = []
        self.aliases: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.edge_evidence: dict[tuple[str, str, str], set[tuple[str, str]]] = defaultdict(set)
        self.observed_pairs: Counter = Counter()
        self.observed_evidence: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)

    def add_node(
        self, node_id: str, node_type: str, name: str, properties: dict | None = None,
        thumbnail: str = "", evidence_count: int = 0,
    ) -> str:
        if not name:
            return ""
        current = self.nodes.get(node_id)
        if current is None:
            self.nodes[node_id] = {
                "id": node_id, "type": node_type, "name": name, "label": name,
                "properties": dict(properties or {}), "thumbnail": thumbnail,
                "evidence_count": evidence_count,
            }
        else:
            current["evidence_count"] += evidence_count
            current["properties"].update(properties or {})
            if thumbnail and not current["thumbnail"]:
                current["thumbnail"] = thumbnail
        return node_id

    def concept(self, node_type: str, value: Any) -> list[str]:
        result = []
        for name in _values(value):
            node_id = _node_id(node_type, name)
            self.add_node(node_id, node_type, name, evidence_count=1)
            result.append(node_id)
        return result

    def add_edge(
        self, source: str, relation: str, target: str, json_path: str,
        image_path: str, confidence: float = 1.0, properties: dict | None = None,
    ):
        if not source or not target:
            return
        key = (source, relation, target)
        edge = self.edges.setdefault(key, {
            "source": source, "type": relation, "target": target,
            "confidence": confidence, "support_count": 0,
            "properties": dict(properties or {}),
        })
        evidence_key = (json_path, image_path)
        if evidence_key not in self.edge_evidence[key]:
            self.edge_evidence[key].add(evidence_key)
            edge["support_count"] += 1
        edge["confidence"] = max(edge["confidence"], confidence)

    def add_record(self, item: dict, json_path: Path):
        rel_json = json_path.relative_to(self.dataset_root).as_posix()
        image_path = item.get("image_path", "")
        opera = normalize_opera(item.get("opera"))
        role = clean_text(item.get("role"))
        rid = item.get("role_id") or role_id(item)
        aid = item.get("appearance_id") or appearance_id(item)
        character_id = _node_id("Character", role)
        opera_id = _node_id("Opera", opera)
        image_id = stable_id("Image", image_path)

        self.add_node(opera_id, "Opera", opera, {"display_name": f"《{opera}》"}, evidence_count=1)
        self.add_node(character_id, "Character", role, evidence_count=1)
        self.add_node(rid, "DramaticRole", f"{opera}·{role}", {
            "opera": opera, "role": role,
        }, thumbnail=image_path, evidence_count=1)
        self.add_node(aid, "Appearance", f"{role}·{item.get('costume_formality') or item.get('costume_type') or '扮相'}", {
            "opera": opera, "role": role, "costume_type": item.get("costume_type", ""),
            "costume_formality": item.get("costume_formality", ""),
            "headdress_type": item.get("headdress_type", ""),
            "makeup_type": item.get("makeup_type", ""),
        }, thumbnail=image_path, evidence_count=1)
        self.add_node(image_id, "Image", Path(image_path).name or item.get("image_id", "图片"), {
            "image_path": image_path, "json_path": rel_json,
            "view_angle": item.get("view_angle", ""),
            "composition": item.get("composition", ""),
        }, thumbnail=image_path, evidence_count=1)

        self.aliases[(role, "character")].add(character_id)
        self.aliases[(opera, "opera")].add(opera_id)
        self.aliases[(f"《{opera}》", "opera")].add(opera_id)
        for alias in as_unique_list(item.get("character_aliases")):
            self.aliases[(alias, "character")].add(character_id)

        self.add_edge(opera_id, "OPERA_HAS_ROLE", rid, rel_json, image_path)
        self.add_edge(rid, "ROLE_REPRESENTS_CHARACTER", character_id, rel_json, image_path)
        self.add_edge(rid, "ROLE_HAS_APPEARANCE", aid, rel_json, image_path)
        self.add_edge(image_id, "IMAGE_DEPICTS_APPEARANCE", aid, rel_json, image_path)

        for dynasty in self.concept("Dynasty", item.get("朝代")):
            self.add_edge(opera_id, "OPERA_SET_IN_DYNASTY", dynasty, rel_json, image_path)

        style_nodes = []
        simple_role = {
            "RoleCategory": ("role_category", "ROLE_BELONGS_TO_CATEGORY"),
            "RoleSubtype": ("role_subtype", "ROLE_BELONGS_TO_SUBTYPE"),
            "CharacterType": ("character_type_normalized", "ROLE_HAS_CHARACTER_TYPE"),
        }
        for node_type, (field, relation) in simple_role.items():
            for target in self.concept(node_type, item.get(field)):
                self.add_edge(rid, relation, target, rel_json, image_path)
                style_nodes.append(target)

        costume_key = "|".join(clean_text(item.get(field)) for field in (
            "costume_type", "costume_color_primary", "costume_color_secondary",
            "costume_pattern", "costume_formality",
        ))
        if costume_key.strip("|"):
            cid = stable_id("CostumeStyle", costume_key)
            cname = clean_text(item.get("clothing")) or costume_key.replace("|", "·")
            self.add_node(cid, "CostumeStyle", cname, {
                field: item.get(field, "") for field in (
                    "costume_type", "costume_color_primary", "costume_color_secondary",
                    "costume_pattern", "costume_formality",
                )
            }, thumbnail=item.get("clothing_crop_path", ""), evidence_count=1)
            self.add_edge(aid, "APPEARANCE_WEAR_COSTUME", cid, rel_json, image_path)
            style_nodes.append(cid)
        headdress_key = "|".join(clean_text(item.get(field)) for field in (
            "headdress_type", "headdress_color", "headdress_decoration",
        ))
        if headdress_key.strip("|"):
            hid = stable_id("HeaddressStyle", headdress_key)
            self.add_node(hid, "HeaddressStyle", clean_text(item.get("headwear")) or headdress_key.replace("|", "·"), {
                "type": item.get("headdress_type", ""),
                "color": item.get("headdress_color", ""),
                "decoration": item.get("headdress_decoration", []),
            }, thumbnail=item.get("head_crop_path", ""), evidence_count=1)
            self.add_edge(aid, "APPEARANCE_USE_HEADDRESS", hid, rel_json, image_path)
            style_nodes.append(hid)
        makeup_key = "|".join(clean_text(item.get(field)) for field in (
            "makeup_type", "face_pattern", "face_color", "beard_type",
        ))
        if makeup_key.strip("|"):
            mid = stable_id("MakeupStyle", makeup_key)
            self.add_node(mid, "MakeupStyle", clean_text(item.get("face")) or makeup_key.replace("|", "·"), {
                "makeup_type": item.get("makeup_type", ""),
                "face_pattern": item.get("face_pattern", ""),
                "face_color": item.get("face_color", ""),
                "beard_type": item.get("beard_type", ""),
            }, thumbnail=item.get("head_crop_path", ""), evidence_count=1)
            self.add_edge(aid, "APPEARANCE_USE_MAKEUP", mid, rel_json, image_path)
            style_nodes.append(mid)

        field_concepts = {
            "CostumeType": "costume_type", "CostumeFormality": "costume_formality",
            "Color": ["costume_color_primary", "costume_color_secondary", "headdress_color", "face_color"],
            "Pattern": "costume_pattern", "Accessory": "costume_accessories",
            "HeaddressType": "headdress_type", "Decoration": "headdress_decoration",
            "FacePattern": "face_pattern", "BeardType": "beard_type", "Prop": "props_normalized",
        }
        for node_type, fields in field_concepts.items():
            fields = fields if isinstance(fields, list) else [fields]
            for field in fields:
                style_nodes.extend(self.concept(node_type, item.get(field)))

        for prop in self.concept("Prop", item.get("props_normalized")):
            self.add_edge(aid, "APPEARANCE_USE_PROP", prop, rel_json, image_path)

        scene_key = "|".join(clean_text(item.get(field)) for field in (
            "scene_type", "scene_mood", "scene_time",
        ))
        if scene_key.strip("|"):
            scene_id = stable_id("SceneContext", scene_key)
            self.add_node(scene_id, "SceneContext", scene_key.replace("|", "·"), {
                "scene_type": item.get("scene_type", ""),
                "scene_mood": item.get("scene_mood", ""),
                "scene_time": item.get("scene_time", ""),
            }, evidence_count=1)
            self.add_edge(image_id, "IMAGE_OBSERVED_IN_SCENE", scene_id, rel_json, image_path)

        image_fields = {
            "Action": ("action_type", "IMAGE_HAS_ACTION"),
            "Emotion": ("emotion", "IMAGE_HAS_EMOTION"),
            "View": ("view_angle", "IMAGE_HAS_VIEW"),
            "Composition": ("composition", "IMAGE_HAS_COMPOSITION"),
            "Quality": ("quality_grade", "IMAGE_HAS_QUALITY"),
            "Gender": ("gender", "IMAGE_HAS_GENDER"),
            "AgeGroup": ("age_group", "IMAGE_HAS_AGE"),
            "BodyType": ("body_type", "IMAGE_HAS_BODY_TYPE"),
        }
        for node_type, (field, relation) in image_fields.items():
            for target in self.concept(node_type, item.get(field)):
                self.add_edge(image_id, relation, target, rel_json, image_path)

        for kind, field in (("head", "head_crop_path"), ("clothing", "clothing_crop_path")):
            crop_path = item.get(field, "")
            if crop_path:
                crop_id = stable_id("Crop", crop_path)
                self.add_node(crop_id, "Crop", f"{role}·{kind}", {
                    "kind": kind, "image_path": crop_path,
                }, thumbnail=crop_path, evidence_count=1)
                self.add_edge(crop_id, "CROP_DERIVED_FROM_IMAGE", image_id, rel_json, image_path)

        unique_style = sorted(set(style_nodes))
        for left, right in itertools.combinations(unique_style, 2):
            pair = (left, right)
            self.observed_pairs[pair] += 1
            self.observed_evidence[pair].add((rel_json, image_path))

        text = " ".join(clean_text(item.get(field)) for field in TEXT_FIELDS)
        self.records.append({
            "image_id": image_id, "json_path": rel_json, "image_path": image_path,
            "head_path": item.get("head_crop_path", ""),
            "clothing_path": item.get("clothing_crop_path", ""),
            "role_id": rid, "appearance_id": aid, "opera": opera, "role": role,
            "text": text, "metadata": item, "signature": _sig(json_path),
        })

    def finalize_observed(self):
        for pair, support in self.observed_pairs.items():
            confidence = min(0.99, 0.35 + 0.12 * support)
            left, right = pair
            key = (left, "OBSERVED_WITH", right)
            self.edges[key] = {
                "source": left, "type": "OBSERVED_WITH", "target": right,
                "confidence": confidence, "support_count": support,
                "properties": {"assertion": "co_occurrence", "not_normative": True},
            }
            self.edge_evidence[key] = self.observed_evidence[pair]

    def _schema(self, connection: sqlite3.Connection):
        connection.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            CREATE TABLE build_info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE nodes (
                id TEXT PRIMARY KEY, type TEXT NOT NULL, name TEXT NOT NULL,
                label TEXT NOT NULL, properties_json TEXT NOT NULL,
                thumbnail TEXT NOT NULL DEFAULT '', evidence_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX nodes_type_name ON nodes(type, name);
            CREATE TABLE edges (
                id TEXT PRIMARY KEY, source TEXT NOT NULL REFERENCES nodes(id),
                type TEXT NOT NULL, target TEXT NOT NULL REFERENCES nodes(id),
                properties_json TEXT NOT NULL, confidence REAL NOT NULL,
                support_count INTEGER NOT NULL, build_version TEXT NOT NULL
            );
            CREATE INDEX edges_source_type ON edges(source, type);
            CREATE INDEX edges_target_type ON edges(target, type);
            CREATE TABLE edge_evidence (
                edge_id TEXT NOT NULL REFERENCES edges(id), json_path TEXT NOT NULL,
                image_path TEXT NOT NULL, scope TEXT NOT NULL,
                PRIMARY KEY(edge_id, json_path, image_path)
            );
            CREATE TABLE aliases (
                alias TEXT NOT NULL, kind TEXT NOT NULL, node_id TEXT NOT NULL REFERENCES nodes(id),
                PRIMARY KEY(alias, kind, node_id)
            );
            CREATE TABLE records (
                image_id TEXT PRIMARY KEY REFERENCES nodes(id), json_path TEXT NOT NULL UNIQUE,
                image_path TEXT NOT NULL UNIQUE, head_path TEXT NOT NULL, clothing_path TEXT NOT NULL,
                role_id TEXT NOT NULL, appearance_id TEXT NOT NULL, opera TEXT NOT NULL,
                role TEXT NOT NULL, text TEXT NOT NULL, metadata_json TEXT NOT NULL,
                signature TEXT NOT NULL
            );
            CREATE INDEX records_role ON records(role, opera);
            CREATE INDEX records_appearance ON records(appearance_id);
            CREATE VIRTUAL TABLE node_fts USING fts5(id UNINDEXED, name, text, tokenize='unicode61');
            CREATE VIRTUAL TABLE record_fts USING fts5(image_id UNINDEXED, role, opera, text, tokenize='unicode61');
        """)

    def write(self):
        self.finalize_observed()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.db_path.with_suffix(".db.tmp")
        temporary.unlink(missing_ok=True)
        connection = sqlite3.connect(temporary)
        try:
            self._schema(connection)
            now = datetime.now().isoformat()
            info = {
                "build_version": BUILD_VERSION, "ontology_version": ONTOLOGY_VERSION,
                "built_at": now, "dataset_root": str(self.dataset_root),
                "node_count": len(self.nodes), "edge_count": len(self.edges),
                "record_count": len(self.records),
            }
            connection.executemany("INSERT INTO build_info VALUES (?, ?)", [
                (key, _json(value) if not isinstance(value, str) else value)
                for key, value in info.items()
            ])
            connection.executemany(
                "INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?, ?)", [
                    (node["id"], node["type"], node["name"], node["label"],
                     _json(node["properties"]), node["thumbnail"], node["evidence_count"])
                    for node in self.nodes.values()
                ],
            )
            edge_rows = []
            evidence_rows = []
            for key, edge in self.edges.items():
                edge_id = stable_id("edge", *key)
                edge_rows.append((
                    edge_id, edge["source"], edge["type"], edge["target"],
                    _json(edge["properties"]), edge["confidence"],
                    edge["support_count"], BUILD_VERSION,
                ))
                evidence_rows.extend(
                    (edge_id, json_path, image_path, "source_json_and_image")
                    for json_path, image_path in self.edge_evidence[key]
                )
            connection.executemany("INSERT INTO edges VALUES (?, ?, ?, ?, ?, ?, ?, ?)", edge_rows)
            connection.executemany("INSERT INTO edge_evidence VALUES (?, ?, ?, ?)", evidence_rows)
            connection.executemany("INSERT INTO aliases VALUES (?, ?, ?)", [
                (alias, kind, node_id)
                for (alias, kind), node_ids in self.aliases.items()
                for node_id in sorted(node_ids)
            ])
            connection.executemany("INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
                (record["image_id"], record["json_path"], record["image_path"],
                 record["head_path"], record["clothing_path"], record["role_id"],
                 record["appearance_id"], record["opera"], record["role"], record["text"],
                 _json(record["metadata"]), record["signature"])
                for record in self.records
            ])
            connection.executemany("INSERT INTO node_fts VALUES (?, ?, ?)", [
                (node["id"], node["name"], clean_text(node["properties"]))
                for node in self.nodes.values()
            ])
            connection.executemany("INSERT INTO record_fts VALUES (?, ?, ?, ?)", [
                (record["image_id"], record["role"], record["opera"], record["text"])
                for record in self.records
            ])
            connection.commit()
        finally:
            connection.close()
        os.replace(temporary, self.db_path)
        self.write_compatibility_export()

    def write_compatibility_export(self):
        legacy = build_kg(self.dataset_root)
        overview_types = {"Dynasty", "Opera", "Character", "DramaticRole", "RoleCategory", "RoleSubtype"}
        overview_nodes = [
            {"id": node["id"], "name": node["name"], "type": node["type"],
             "thumbnail": node["thumbnail"], "evidence_count": node["evidence_count"]}
            for node in self.nodes.values() if node["type"] in overview_types
        ]
        overview_ids = {node["id"] for node in overview_nodes}
        overview_edges = [
            {"source": edge["source"], "target": edge["target"], "relation": edge["type"],
             "confidence": edge["confidence"], "support_count": edge["support_count"]}
            for edge in self.edges.values()
            if edge["source"] in overview_ids and edge["target"] in overview_ids
        ]
        legacy["semantic_graph"] = {"nodes": overview_nodes, "edges": overview_edges}
        legacy["ontology"] = {
            "version": ONTOLOGY_VERSION, "node_types": NODE_TYPES,
            "edge_types": EDGE_TYPES, "storage": "sqlite",
        }
        legacy["metadata"].update({
            "graph_build_version": BUILD_VERSION, "ontology_version": ONTOLOGY_VERSION,
            "semantic_nodes": len(self.nodes), "semantic_edges": len(self.edges),
            "sqlite_path": str(self.db_path),
        })
        write_json(self.export_path, legacy)

    def build(self) -> dict:
        kg = build_kg(self.dataset_root)
        path_by_image = {
            path.relative_to(self.dataset_root).as_posix(): path
            for path in self.dataset_root.rglob("*.json")
            if "_ignored" not in path.parts
        }
        by_source = {item.get("image_path", ""): item for item in kg["images"]}
        for json_path in sorted(path_by_image.values()):
            try:
                item = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            image_path = item.get("image_path", "")
            if image_path in by_source:
                merged = dict(by_source[image_path])
                merged.update(item)
                self.add_record(merged, json_path)
        self.write()
        return {
            "build_version": BUILD_VERSION, "ontology_version": ONTOLOGY_VERSION,
            "records": len(self.records), "nodes": len(self.nodes), "edges": len(self.edges),
            "database": str(self.db_path), "export": str(self.export_path),
        }


class GraphStore:
    ROLE_CONCEPT_RELATIONS = {
        "RoleCategory": "ROLE_BELONGS_TO_CATEGORY",
        "RoleSubtype": "ROLE_BELONGS_TO_SUBTYPE",
        "CharacterType": "ROLE_HAS_CHARACTER_TYPE",
    }

    def __init__(self, path: Path | str = PATHS["graph_db"]):
        self.path = Path(path)

    def connect(self):
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def status(self) -> dict:
        if not self.path.exists():
            return {"ready": False, "path": str(self.path)}
        with closing(self.connect()) as db:
            info = {row["key"]: row["value"] for row in db.execute("SELECT * FROM build_info")}
        return {"ready": True, "path": str(self.path), **info}

    def ontology(self) -> dict:
        with closing(self.connect()) as db:
            node_counts = {row[0]: row[1] for row in db.execute(
                "SELECT type, COUNT(*) FROM nodes GROUP BY type ORDER BY type"
            )}
            edge_counts = {row[0]: row[1] for row in db.execute(
                "SELECT type, COUNT(*) FROM edges GROUP BY type ORDER BY type"
            )}
        return {"version": ONTOLOGY_VERSION, "node_types": node_counts, "edge_types": edge_counts}

    def resolve(self, text: str, kinds: list[str] | None = None, limit: int = 20) -> list[dict]:
        text = clean_text(text)
        with closing(self.connect()) as db:
            params: list[Any] = [text, f"%{text}%", f"%{text}%"]
            where = "(a.alias = ? OR a.alias LIKE ? OR n.name LIKE ?)"
            if kinds:
                where += " AND n.type IN ({})".format(",".join("?" for _ in kinds))
                params.extend(kinds)
            params.append(max(1, min(limit, 100)))
            rows = db.execute(
                f"SELECT DISTINCT n.* FROM aliases a JOIN nodes n ON n.id=a.node_id WHERE {where} LIMIT ?",
                params,
            ).fetchall()
        return [self._node(row) for row in rows]

    def entity(self, node_id: str, depth: int = 1, limit: int = 200) -> dict | None:
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM nodes WHERE id=?", (node_id,)).fetchone()
            if not row:
                return None
            nodes = {node_id: self._node(row)}
            edges = []
            frontier = {node_id}
            seen = {node_id}
            for _ in range(max(0, min(depth, 3))):
                if not frontier or len(edges) >= limit:
                    break
                marks = ",".join("?" for _ in frontier)
                found = db.execute(
                    f"SELECT * FROM edges WHERE source IN ({marks}) OR target IN ({marks}) LIMIT ?",
                    [*frontier, *frontier, limit - len(edges)],
                ).fetchall()
                next_frontier = set()
                for edge in found:
                    data = self._edge(edge)
                    edges.append(data)
                    for candidate in (edge["source"], edge["target"]):
                        if candidate not in seen:
                            next_frontier.add(candidate)
                            seen.add(candidate)
                frontier = next_frontier
            if seen:
                marks = ",".join("?" for _ in seen)
                for item in db.execute(f"SELECT * FROM nodes WHERE id IN ({marks})", list(seen)):
                    nodes[item["id"]] = self._node(item)
        return {"entity": nodes[node_id], "nodes": list(nodes.values()), "edges": edges}

    def overview(self, limit: int = 1200) -> dict:
        types = (
            "Dynasty", "Opera", "DramaticRole", "Appearance", "Image",
            "RoleCategory", "RoleSubtype", "CostumeType", "CostumeStyle",
            "HeaddressType", "HeaddressStyle", "MakeupStyle", "BeardType",
            "FacePattern", "SceneContext", "Prop", "Action", "Color",
        )
        with closing(self.connect()) as db:
            marks = ",".join("?" for _ in types)
            rows = db.execute(
                f"""SELECT * FROM (
                    SELECT *,row_number() OVER (PARTITION BY type ORDER BY evidence_count DESC,id) type_rank
                    FROM nodes WHERE type IN ({marks})
                ) ORDER BY type_rank,evidence_count DESC,id LIMIT ?""",
                [*types, limit],
            ).fetchall()
            ids = [row["id"] for row in rows]
            edges = []
            if ids:
                id_marks = ",".join("?" for _ in ids)
                edges = db.execute(
                    f"SELECT * FROM edges WHERE source IN ({id_marks}) AND target IN ({id_marks})",
                    [*ids, *ids],
                ).fetchall()
        return {"nodes": [self._node(row) for row in rows], "edges": [self._edge(row) for row in edges]}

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
                grouped[row["related_role_id"]].append({
                    "type": row["entity_type"], "name": row["entity_name"],
                    "relation": row["relation_type"],
                })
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
            for name in names if clean_text(name)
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
                grouped[row["role_id"]].append({
                    "type": row["type"], "name": row["name"],
                    "relation": row["relation_type"],
                })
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
    def _node(row):
        return {
            "id": row["id"], "type": row["type"], "name": row["name"],
            "label": row["label"], "properties": json.loads(row["properties_json"]),
            "thumbnail": row["thumbnail"], "evidence_count": row["evidence_count"],
        }

    @staticmethod
    def _edge(row):
        return {
            "id": row["id"], "source": row["source"], "target": row["target"],
            "type": row["type"], "properties": json.loads(row["properties_json"]),
            "confidence": row["confidence"], "support_count": row["support_count"],
        }

    @staticmethod
    def _record(row, score: float | None = None):
        result = {
            "image_id": row["image_id"], "json_path": row["json_path"],
            "image_path": row["image_path"], "head_path": row["head_path"],
            "clothing_path": row["clothing_path"], "role_id": row["role_id"],
            "appearance_id": row["appearance_id"], "opera": row["opera"],
            "role": row["role"], "metadata": json.loads(row["metadata_json"]),
        }
        if score is not None:
            result["fts_score"] = score
        return result


def re_split(text: str) -> list[str]:
    import re
    return re.findall(r"[\w\u4e00-\u9fff]+", clean_text(text))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PATHS["dataset_root"])
    parser.add_argument("--db", type=Path, default=PATHS["graph_db"])
    parser.add_argument("--export", type=Path, default=PATHS["graph_json"])
    args = parser.parse_args()
    result = GraphBuilder(args.root, args.db, args.export).build()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
