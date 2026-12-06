import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from threading import RLock
from urllib.parse import quote
from uuid import uuid4

from PIL import Image, ImageOps

from build_kg import build_kg
from graph_store import GraphBuilder
from ontology import normalized_record
from vector_index import VectorIndexer
from record_schema import (
    STANDARD_FIELDS,
    as_list,
    build_standard_record,
    inspect_uploaded_json,
    normalize_input_fields,
    validate_strict_record,
)
MAX_BATCH_SIZE = 20
MAX_MANIFEST_SIZE = 5000
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_SIDE = 2048


class DuplicateImageError(RuntimeError):
    def __init__(self, duplicates):
        self.duplicates = duplicates
        super().__init__("检测到重复图片")


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _clean_name(value, fallback):
    value = str(value or fallback).strip().strip("《》")
    value = re.sub(r"[\\/:*?\"<>|\s]+", "", value)
    return value[:40] or fallback


def _encoded_path(path):
    return "/".join(quote(part, safe="") for part in str(path).split("/"))


class RecordStore:

    def __init__(
        self,
        dataset_root,
        kg_file,
        image_analyzer=None,
        crop_detector=None,
        image_index=None,
        graph_db=None,
        vector_state=None,
        sync_multimodal=True,
    ):
        self.dataset_root = Path(dataset_root).resolve()
        self.kg_file = Path(kg_file).resolve()
        self.graph_db = Path(graph_db or self.kg_file.with_suffix(".db")).resolve()
        self.vector_state = Path(
            vector_state or self.kg_file.with_name("vector_index.jsonl")
        ).resolve()
        self.image_analyzer = image_analyzer
        self.crop_detector = crop_detector
        self.image_index = image_index
        self.sync_multimodal = bool(sync_multimodal)
        self.lock = RLock()

    def _load_kg(self):
        with open(self.kg_file, "r", encoding="utf-8") as file:
            return json.load(file)

    def _write_kg(self, kg):
        target = self.kg_file.with_suffix(".json.tmp")
        with open(target, "w", encoding="utf-8") as file:
            json.dump(kg, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(target, self.kg_file)

    def _rebuild(self):
        GraphBuilder(self.dataset_root, self.graph_db, self.kg_file).build()
        if self.sync_multimodal:
            VectorIndexer(self.graph_db, self.dataset_root, self.vector_state).run()
        return self._load_kg()

    def _inside(self, path):
        path = Path(path).resolve()
        return path == self.dataset_root or self.dataset_root in path.parents

    def _record_path(self, record_id, required=True):
        value = str(record_id or "").replace("\\", "/").strip().lstrip("/")
        if not value or not value.lower().endswith(".json"):
            raise ValueError("记录id必须是数据集内的json相对路径")
        path = (self.dataset_root / value).resolve()
        if not self._inside(path):
            raise ValueError("记录路径越界")
        if required and not path.is_file():
            raise FileNotFoundError(value)
        return path

    def _manifest_path(self, value, suffixes):
        raw = str(value or "").replace("\\", "/").strip()
        if not raw or raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
            raise ValueError("必须使用数据目录内的相对路径")
        path = (self.dataset_root / raw).resolve()
        if not self._inside(path) or "_ignored" in path.relative_to(
            self.dataset_root
        ).parts:
            raise ValueError("路径越界或指向禁用目录")
        if path.suffix.lower() not in suffixes:
            raise ValueError("文件扩展名不符合要求")
        if not path.is_file():
            raise FileNotFoundError(raw)
        return path, path.relative_to(self.dataset_root).as_posix()

    def initialize_duplicate_index(self):
        if self.image_index is None:
            raise RuntimeError("图片向量索引尚未初始化")
        with self.lock:
            return self.image_index.load_and_sync(self._load_kg())

    def _canonical_role(self, role, kg):
        role = str(role or "").strip()
        if not role:
            raise ValueError("role不能为空")
        return kg.get("alias_index", {}).get(role, role), role

    def _canonical_opera(self, opera, kg):
        raw = str(opera or "").strip()
        if not raw:
            return ""
        normalized = raw.strip("《》").replace(" ", "")
        for existing in kg.get("opera_index", {}):
            if existing.strip("《》").replace(" ", "") == normalized:
                return existing
        return f"《{normalized}》"

    def _next_folder_number(self):
        numbers = []
        for path in self.dataset_root.iterdir():
            if not path.is_dir():
                continue
            match = re.match(r"^(\d{4})_", path.name)
            if match:
                numbers.append(int(match.group(1)))
        return max(numbers, default=0) + 1

    def _folder_for_opera(self, opera, kg, reserved):
        if opera in reserved:
            return reserved[opera]
        info = kg.get("opera_index", {}).get(opera, {}) if opera else {}
        for folder in info.get("folders", []):
            if (self.dataset_root / folder).is_dir():
                reserved[opera] = folder
                return folder
        clean = _clean_name(opera, "未分类")
        existing = next(
            (
                path.name
                for path in self.dataset_root.iterdir()
                if path.is_dir()
                and re.match(r"^\d{4}_", path.name)
                and path.name.split("_", 1)[1] == clean
            ),
            None,
        )
        if existing:
            reserved[opera] = existing
            return existing
        used = {
            int(match.group(1))
            for name in reserved.values()
            if (match := re.match(r"^(\d{4})_", name))
        }
        number = self._next_folder_number()
        while number in used or (self.dataset_root / f"{number:04d}_{clean}").exists():
            number += 1
        folder = f"{number:04d}_{clean}"
        reserved[opera] = folder
        return folder

    def _next_image_number(self, folder, counters):
        if folder not in counters:
            numbers = []
            target = self.dataset_root / folder
            if target.is_dir():
                for path in target.glob("img_*.json"):
                    match = re.match(r"^img_(\d+)_", path.stem)
                    if match:
                        numbers.append(int(match.group(1)))
            counters[folder] = max(numbers, default=0)
        counters[folder] += 1
        return counters[folder]

    def _decode_image(self, storage):
        if not storage or not storage.filename:
            raise ValueError("必须上传图片")
        try:
            with Image.open(storage.stream) as source:
                source.verify()
            storage.stream.seek(0)
            with Image.open(storage.stream) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except Exception as error:
            raise ValueError(f"无法读取图片 {storage.filename}: {error}") from error
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError(f"图片 {storage.filename} 像素过大")
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        return image

    def _save_jpeg(self, image, path, quality=88):
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, "JPEG", quality=quality, optimize=True, progressive=True)

    def _save_images(self, image, stage_root, image_rel, crop_dir_rel):
        if self.crop_detector is None:
            raise RuntimeError("YOLO裁剪模型尚未初始化")
        image_target = stage_root / image_rel
        self._save_jpeg(image, image_target, quality=90)
        head, clothing, detection = self.crop_detector.crop(image)
        self._save_jpeg(head, stage_root / crop_dir_rel / "head.jpg", quality=88)
        self._save_jpeg(
            clothing,
            stage_root / crop_dir_rel / "clothing.jpg",
            quality=88,
        )
        return image.width, image.height, detection

    def _read_json_uploads(self, json_files):
        parsed = []
        for storage in json_files:
            if not storage or not storage.filename:
                continue
            try:
                storage.stream.seek(0)
                value = json.loads(storage.stream.read().decode("utf-8-sig"))
            except (UnicodeDecodeError, ValueError) as error:
                raise ValueError(f"JSON文件 {storage.filename} 无法读取: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"JSON文件 {storage.filename} 的根节点必须是对象")
            parsed.append(value)
        return parsed

    def _parse_records(self, raw_records, count, fallback, json_files):
        uploaded = self._read_json_uploads(json_files)
        if len(uploaded) == 1 and count > 1:
            uploaded = uploaded * count
        elif uploaded and len(uploaded) != count:
            raise ValueError("JSON文件必须只传一个供全部图片复用，或与图片数量一致")
        if raw_records:
            try:
                records = json.loads(raw_records)
            except (TypeError, ValueError) as error:
                raise ValueError(f"records不是有效JSON: {error}") from error
            if isinstance(records, dict):
                records = [records]
        else:
            records = [{} for _ in range(count)]
        if not isinstance(records, list) or not records:
            raise ValueError("records必须是对象或非空数组")
        if len(records) == 1 and count > 1 and not raw_records:
            records = records * count
        if len(records) != count:
            raise ValueError("图片记录数量必须与records数量一致")
        if len(records) > MAX_BATCH_SIZE:
            raise ValueError(f"一次最多上传{MAX_BATCH_SIZE}条记录")
        if any(not isinstance(record, dict) for record in records):
            raise ValueError("records中的每一项必须是JSON对象")
        parsed = []
        for index, record in enumerate(records):
            explicit = dict(record)
            for key, value in (fallback or {}).items():
                if value not in (None, ""):
                    explicit[key] = value
            explicit = normalize_input_fields(explicit)
            if not str(explicit.get("role") or "").strip():
                raise ValueError(f"第{index + 1}条记录必须由用户提供role")
            uploaded_item = uploaded[index] if uploaded else None
            context = dict(uploaded_item or {})
            context.update(explicit)
            parsed.append(
                {
                    "explicit": explicit,
                    "context": normalize_input_fields(context),
                    "uploaded": uploaded_item,
                }
            )
        return parsed

    def add(
        self,
        files=None,
        raw_records=None,
        fallback=None,
        json_files=None,
    ):
        fallback = fallback or {}
        files = [file for file in (files or []) if file and file.filename]
        json_files = [file for file in (json_files or []) if file and file.filename]
        if not files:
            raise ValueError("必须上传整体人物图片")
        if self.image_analyzer is None:
            raise RuntimeError("百炼图片分析模型尚未初始化")
        if self.crop_detector is None:
            raise RuntimeError("YOLO裁剪模型尚未初始化")
        count = len(files)
        records = self._parse_records(
            raw_records,
            count,
            fallback,
            json_files,
        )
        with self.lock:
            kg = self._load_kg()
            if self.image_index is None:
                raise RuntimeError("图片向量索引尚未初始化")
            decoded_images = [self._decode_image(storage) for storage in files]
            image_vectors = self.image_index.embed_images(decoded_images)
            duplicates = self.image_index.find_duplicates(image_vectors)
            if duplicates:
                raise DuplicateImageError(duplicates)
            operation_id = f"add_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
            pending_root = self.dataset_root / "_ignored" / "api_pending" / operation_id
            reserved = {}
            counters = {}
            prepared = []
            inserted = []
            indexed_paths = []
            try:
                for index, raw in enumerate(records):
                    explicit = raw["explicit"]
                    role, original_role = self._canonical_role(explicit.get("role"), kg)
                    opera = self._canonical_opera(raw["context"].get("opera"), kg)
                    folder = self._folder_for_opera(opera, kg, reserved)
                    number = self._next_image_number(folder, counters)
                    stem = f"img_{number:06d}_{_clean_name(role, '未知角色')}"
                    image_rel = f"{folder}/{stem}.jpg"
                    json_rel = f"{folder}/{stem}.json"
                    crop_rel = f"{folder}/{stem}"
                    image = decoded_images[index]
                    width, height, crop_detection = self._save_images(
                        image,
                        pending_root,
                        image_rel,
                        crop_rel,
                    )

                    uploaded = raw["uploaded"]
                    model_fields = {}
                    model_info = {}
                    if uploaded is None:
                        model_fields, model_info = self.image_analyzer.analyze(
                            image, role, opera
                        )
                        validation = {
                            "source": "model_generated",
                            "original_complete": False,
                            "missing_fields": [],
                            "invalid_type_fields": [],
                            "invalid_enum_fields": {},
                            "ignored_fields": [],
                            "model_used": True,
                        }
                    else:
                        uploaded, validation = inspect_uploaded_json(uploaded)
                        fields_to_fill = set(validation["missing_fields"]) | set(
                            validation["invalid_type_fields"]
                        ) | set(validation["invalid_enum_fields"])
                        for field in (
                            set(validation["invalid_type_fields"])
                            | set(validation["invalid_enum_fields"])
                        ):
                            uploaded.pop(field, None)
                        if (
                            fields_to_fill
                            and self.image_analyzer.complete_incomplete_json
                        ):
                            model_fields, model_info = self.image_analyzer.analyze(
                                image, role, opera
                            )
                        validation.update(
                            source="uploaded",
                            model_used=bool(model_fields),
                        )

                    merged = dict(model_fields)
                    if uploaded is not None:
                        merged.update(uploaded)
                    merged.update(explicit)
                    record = build_standard_record(
                        merged, role, original_role, opera
                    )
                    record.update(
                        image_id=f"api_{uuid4().hex[:12]}",
                        image_path=image_rel,
                        head_crop_path=f"{crop_rel}/head.jpg",
                        clothing_crop_path=f"{crop_rel}/clothing.jpg",
                        source_json_path=json_rel,
                    )
                    record, _ = normalized_record(record, source="record_upload")
                    validation.update(
                        completed=set(STANDARD_FIELDS).issubset(record),
                        standard_field_count=len(STANDARD_FIELDS),
                        model=model_info.get("model", ""),
                        model_returned_fields=model_info.get(
                            "returned_fields", []
                        ),
                        model_invalid_enum_fields=model_info.get(
                            "invalid_enum_fields", {}
                        ),
                    )
                    json_target = pending_root / json_rel
                    json_target.parent.mkdir(parents=True, exist_ok=True)
                    with open(json_target, "w", encoding="utf-8") as file:
                        json.dump(record, file, ensure_ascii=False, indent=2)
                        file.write("\n")
                    prepared.append(
                        {
                            "index": index,
                            "record": record,
                            "json_path": json_rel,
                            "image_width": width,
                            "image_height": height,
                            "json_validation": validation,
                            "crop_detection": crop_detection,
                        }
                    )
                for item in prepared:
                    record = item["record"]
                    paths = [
                        item["json_path"],
                        record["image_path"],
                        record["head_crop_path"],
                        record["clothing_crop_path"],
                    ]
                    for rel_path in paths:
                        source = pending_root / rel_path
                        target = self.dataset_root / rel_path
                        if target.exists():
                            raise FileExistsError(rel_path)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(source), str(target))
                        inserted.append(target)
                indexed_paths = [
                    item["record"]["image_path"] for item in prepared
                ]
                self.image_index.add(indexed_paths, image_vectors)
                new_kg = self._rebuild()
            except Exception:
                if indexed_paths:
                    self.image_index.remove(indexed_paths)
                for path in reversed(inserted):
                    if path.is_file():
                        path.unlink()
                self._remove_empty_parents(inserted)
                shutil.rmtree(pending_root, ignore_errors=True)
                raise
            shutil.rmtree(pending_root, ignore_errors=True)
            return {
                "operation_id": operation_id,
                "added_count": len(prepared),
                "items": [
                    self._public_item(
                        item["record"],
                        item["json_path"],
                        item["json_validation"],
                        item["crop_detection"],
                    )
                    for item in prepared
                ],
                "graph": self._graph_summary(new_kg),
                "kg": new_kg,
            }

    def import_manifest(self, storage):
        if not storage or not storage.filename:
            raise ValueError("必须上传manifest文件")
        try:
            storage.stream.seek(0)
            manifest = json.loads(storage.stream.read().decode("utf-8-sig"))
        except (UnicodeDecodeError, ValueError) as error:
            raise ValueError(f"manifest不是有效JSON: {error}") from error
        if not isinstance(manifest, dict) or not isinstance(
            manifest.get("records"), list
        ):
            raise ValueError("manifest根节点必须包含records数组")
        records = manifest["records"]
        if not records:
            raise ValueError("records不能为空")
        if len(records) > MAX_MANIFEST_SIZE:
            raise ValueError(f"records最多包含{MAX_MANIFEST_SIZE}条")

        if self.image_index is None:
            raise RuntimeError("图片向量索引尚未初始化")
        errors = []
        validated = []
        seen_images = set()
        seen_json = set()
        with self.lock:
            kg = self._load_kg()
            registered_paths = {
                str(item.get("image_path") or "").replace("\\", "/")
                for item in kg.get("images", [])
            }
            for index, item in enumerate(records):
                item_errors = []
                duplicate_error = None
                image_file = None
                image_rel = ""
                json_rel = ""
                if not isinstance(item, dict):
                    item_errors.append("记录必须是对象")
                elif set(item) != {"image_path", "json_path"}:
                    item_errors.append("记录只能包含image_path和json_path")
                else:
                    try:
                        image_file, image_rel = self._manifest_path(
                            item.get("image_path"),
                            {".jpg", ".jpeg", ".png", ".webp"},
                        )
                    except (ValueError, FileNotFoundError) as error:
                        item_errors.append(f"image_path: {error}")
                    try:
                        json_file, json_rel = self._manifest_path(
                            item.get("json_path"), {".json"}
                        )
                    except (ValueError, FileNotFoundError) as error:
                        item_errors.append(f"json_path: {error}")
                        json_file = None

                    if image_rel in seen_images:
                        duplicate_error = {
                            "matched_image_path": image_rel,
                            "match_type": "manifest_path",
                            "similarity": 1.0,
                        }
                        item_errors.append("image_path重复")
                    if image_rel in registered_paths:
                        duplicate_error = {
                            "matched_image_path": image_rel,
                            "match_type": "registered_path",
                            "similarity": 1.0,
                        }
                        item_errors.append("图片路径已存在于图谱")
                    if json_rel in seen_json:
                        item_errors.append("json_path重复")
                    if image_rel:
                        seen_images.add(image_rel)
                    if json_rel:
                        seen_json.add(json_rel)

                    metadata = None
                    if json_file:
                        try:
                            metadata = json.loads(
                                json_file.read_text(encoding="utf-8-sig")
                            )
                        except (OSError, UnicodeDecodeError, ValueError) as error:
                            item_errors.append(f"JSON文件无法读取: {error}")
                        if metadata is not None:
                            item_errors.extend(validate_strict_record(metadata))
                    if metadata and image_rel and metadata.get("image_path") != image_rel:
                        item_errors.append("JSON中的image_path与清单不一致")
                    if metadata and json_rel and metadata.get("source_json_path") != json_rel:
                        item_errors.append("JSON中的source_json_path与清单不一致")
                    if metadata:
                        for field in ("head_crop_path", "clothing_crop_path"):
                            try:
                                self._manifest_path(
                                    metadata.get(field),
                                    {".jpg", ".jpeg", ".png", ".webp"},
                                )
                            except (ValueError, FileNotFoundError) as error:
                                item_errors.append(f"{field}: {error}")
                    if image_file:
                        try:
                            with Image.open(image_file) as image:
                                image.verify()
                        except Exception as error:
                            item_errors.append(f"图片无法读取: {error}")

                if item_errors:
                    errors.append(
                        {
                            "index": index,
                            "image_path": item.get("image_path", "")
                            if isinstance(item, dict)
                            else "",
                            "json_path": item.get("json_path", "")
                            if isinstance(item, dict)
                            else "",
                            "messages": item_errors,
                            "code": "duplicate_image"
                            if duplicate_error
                            else "validation_error",
                            "duplicate": duplicate_error or {},
                        }
                    )
                else:
                    validated.append(
                        {
                            "index": index,
                            "image_file": image_file,
                            "image_path": image_rel,
                            "json_path": json_rel,
                        }
                    )

            if errors:
                return self._manifest_failure(records, errors)

            image_vectors = self.image_index.embed_paths(
                [item["image_file"] for item in validated]
            )
            duplicates = self.image_index.find_duplicates(
                image_vectors,
                [item["image_path"] for item in validated],
            )
            if duplicates:
                for duplicate in duplicates:
                    item = validated[duplicate["index"]]
                    errors.append(
                        {
                            "index": item["index"],
                            "image_path": item["image_path"],
                            "json_path": item["json_path"],
                            "messages": [
                                "重复图片，已匹配: "
                                + duplicate["matched_image_path"]
                            ],
                            "code": "duplicate_image",
                            "duplicate": duplicate,
                        }
                    )
                return self._manifest_failure(records, errors)

            indexed_paths = [item["image_path"] for item in validated]
            self.image_index.add(indexed_paths, image_vectors)
            try:
                new_kg = self._rebuild()
            except Exception:
                self.image_index.remove(indexed_paths)
                raise
            return {
                "success": True,
                "total_count": len(records),
                "imported_count": len(validated),
                "failed_count": 0,
                "errors": [],
                "graph": self._graph_summary(new_kg),
                "kg": new_kg,
            }

    def _manifest_failure(self, records, errors):
        return {
            "success": False,
            "total_count": len(records),
            "imported_count": 0,
            "failed_count": len(errors),
            "errors": sorted(errors, key=lambda item: item["index"]),
        }

    def _remove_empty_parents(self, paths):
        parents = sorted(
            {parent for path in paths for parent in path.parents if self._inside(parent)},
            key=lambda path: len(path.parts),
            reverse=True,
        )
        for parent in parents:
            if parent == self.dataset_root:
                continue
            try:
                parent.rmdir()
            except OSError:
                pass

    def _paths_for_record(self, json_path):
        with open(json_path, "r", encoding="utf-8") as file:
            record = json.load(file)
        paths = [json_path]
        for field in ("image_path", "head_crop_path", "clothing_crop_path"):
            value = record.get(field)
            if not value:
                continue
            path = (self.dataset_root / str(value)).resolve()
            if self._inside(path) and path.is_file():
                paths.append(path)
        unique = []
        seen = set()
        for path in paths:
            if path not in seen:
                seen.add(path)
                unique.append(path)
        return record, unique

    def delete(self, record_ids, confirm=False, permanent=False):
        if not confirm:
            raise ValueError("删除前必须传入confirm=true")
        if isinstance(record_ids, str):
            record_ids = [record_ids]
        if not isinstance(record_ids, list) or not record_ids:
            raise ValueError("ids必须是非空数组")
        if len(record_ids) > 100:
            raise ValueError("一次最多删除100条记录")
        if len(record_ids) != len(set(record_ids)):
            raise ValueError("ids中存在重复记录")
        with self.lock:
            old_kg = self._load_kg()
            json_paths = [self._record_path(record_id) for record_id in record_ids]
            delete_id = f"delete_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
            trash_root = self.dataset_root / "_ignored" / "api_trash" / delete_id
            moved = []
            manifest_items = []
            try:
                for json_path in json_paths:
                    record, paths = self._paths_for_record(json_path)
                    manifest_items.append(
                        {
                            "record_id": json_path.relative_to(self.dataset_root).as_posix(),
                            "role": record.get("role", ""),
                            "opera": record.get("opera", ""),
                            "image_path": record.get("image_path", ""),
                            "paths": [path.relative_to(self.dataset_root).as_posix() for path in paths],
                        }
                    )
                    for source in paths:
                        rel_path = source.relative_to(self.dataset_root)
                        target = trash_root / rel_path
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(source), str(target))
                        moved.append((source, target))
                trash_root.mkdir(parents=True, exist_ok=True)
                with open(trash_root / "manifest.json", "w", encoding="utf-8") as file:
                    json.dump(
                        {"delete_id": delete_id, "deleted_at": _now(), "items": manifest_items},
                        file,
                        ensure_ascii=False,
                        indent=2,
                    )
                    file.write("\n")
                new_kg = self._rebuild()
                if self.image_index is not None:
                    self.image_index.remove(
                        [item["image_path"] for item in manifest_items]
                    )
            except Exception:
                for original, trash in reversed(moved):
                    if trash.exists():
                        original.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(trash), str(original))
                shutil.rmtree(trash_root, ignore_errors=True)
                self._write_kg(old_kg)
                if self.image_index is not None:
                    try:
                        self.image_index.load_and_sync(old_kg)
                    except Exception:
                        pass
                raise
            self._remove_empty_parents([source for source, _ in moved])
            if permanent:
                shutil.rmtree(trash_root, ignore_errors=True)
            return {
                "delete_id": "" if permanent else delete_id,
                "deleted_count": len(manifest_items),
                "items": manifest_items,
                "graph": self._graph_summary(new_kg),
                "restorable": not permanent,
                "kg": new_kg,
            }

    def restore(self, delete_id):
        delete_id = str(delete_id or "").strip()
        if not re.fullmatch(r"delete_[0-9_]+_[0-9a-f]{8}", delete_id):
            raise ValueError("delete_id格式错误")
        with self.lock:
            old_kg = self._load_kg()
            trash_root = self.dataset_root / "_ignored" / "api_trash" / delete_id
            manifest_path = trash_root / "manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(delete_id)
            with open(manifest_path, "r", encoding="utf-8") as file:
                manifest = json.load(file)
            restored = []
            try:
                for item in manifest.get("items", []):
                    for rel_path in item.get("paths", []):
                        source = trash_root / rel_path
                        target = self.dataset_root / rel_path
                        if target.exists():
                            raise FileExistsError(rel_path)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(source), str(target))
                        restored.append((source, target))
                new_kg = self._rebuild()
                if self.image_index is not None:
                    self.image_index.load_and_sync(new_kg)
            except Exception:
                for source, target in reversed(restored):
                    if target.exists():
                        source.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(target), str(source))
                self._write_kg(old_kg)
                if self.image_index is not None:
                    try:
                        self.image_index.load_and_sync(old_kg)
                    except Exception:
                        pass
                raise
            shutil.rmtree(trash_root, ignore_errors=True)
            return {
                "delete_id": delete_id,
                "restored_count": len(manifest.get("items", [])),
                "items": manifest.get("items", []),
                "graph": self._graph_summary(new_kg),
                "kg": new_kg,
            }

    def _graph_summary(self, kg):
        graph = kg.get("graph", {})
        metadata = kg.get("metadata", {})
        return {
            "total_images": metadata.get("total_images", 0),
            "total_characters": metadata.get("total_characters", 0),
            "total_operas": metadata.get("total_operas", 0),
            "nodes": len(graph.get("nodes", [])),
            "edges": len(graph.get("edges", [])),
        }

    def _public_item(
        self,
        record,
        json_path,
        json_validation=None,
        crop_detection=None,
    ):
        image_path = record.get("image_path", "")
        image_file = self.dataset_root / image_path if image_path else None
        json_file = self.dataset_root / str(json_path)
        item = {
            "id": str(json_path).replace("\\", "/"),
            "role": record.get("role", ""),
            "opera": record.get("opera", ""),
            "description": record.get("description", ""),
            "aliases": record.get("character_aliases", []),
            "image_path": image_path,
            "image_url": f"/image/{_encoded_path(image_path)}" if image_path else "",
            "thumb_url": f"/thumb/{_encoded_path(image_path)}" if image_path else "",
            "head_crop_path": record.get("head_crop_path", ""),
            "clothing_crop_path": record.get("clothing_crop_path", ""),
            "managed": str(record.get("image_id", "")).startswith("api_"),
            "created_at": (
                datetime.fromtimestamp(json_file.stat().st_mtime).isoformat(
                    timespec="seconds"
                )
                if json_file.is_file()
                else ""
            ),
            "file_size": image_file.stat().st_size if image_file and image_file.is_file() else 0,
            "metadata": record,
        }
        if json_validation is not None:
            item["json_validation"] = json_validation
        if crop_detection is not None:
            item["crop_detection"] = crop_detection
        return item

    def list(self, query="", page=1, page_size=24):
        with self.lock:
            query = str(query or "").strip().lower()
            page = max(int(page or 1), 1)
            page_size = min(max(int(page_size or 24), 1), 100)
            kg = self._load_kg()
            items = []
            for record in kg.get("images", []):
                image_path = record.get("image_path", "")
                json_rel = str(Path(image_path).with_suffix(".json")).replace("\\", "/")
                json_path = self.dataset_root / json_rel
                if not json_path.is_file():
                    continue
                searchable = " ".join(
                    [
                        str(record.get("role", "")),
                        str(record.get("opera", "")),
                        str(record.get("description", "")),
                        " ".join(as_list(record.get("character_aliases"))),
                    ]
                ).lower()
                if query and query not in searchable:
                    continue
                items.append(self._public_item(record, json_rel))
            items.sort(key=lambda item: (item["opera"], item["role"], item["id"]))
            total = len(items)
            start = (page - 1) * page_size
            return {
                "page": page,
                "page_size": page_size,
                "total": total,
                "pages": max((total + page_size - 1) // page_size, 1),
                "items": items[start : start + page_size],
                "graph": self._graph_summary(kg),
            }
