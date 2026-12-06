import os
import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from ablation_image_models import MODELS_BY_ID, QWEN

MODES = ('E1', 'E2', 'E3', 'E4', 'E5', 'E6')
BATCH_PATTERN = re.compile(r'[0-9]{10}(?:_[0-9]{2,})?')


def split_target(target):
    if not isinstance(target, str):
        raise ValueError('实验批次无效')
    batch, separator, model = target.partition('~')
    if not BATCH_PATTERN.fullmatch(batch) or (separator and (model not in MODELS_BY_ID or model == QWEN)):
        raise ValueError('实验批次或生图模型无效')
    return batch, model or QWEN


def model_target(batch, model):
    return batch if model == QWEN else f'{batch}~{model}'


class BatchStore:
    def __init__(self, root):
        self.root = Path(root)

    def create(self, model=QWEN):
        started = datetime.now(ZoneInfo('Asia/Shanghai'))
        name = started.strftime('%Y%m%d%H')
        self.root.mkdir(parents=True, exist_ok=True)
        index = 1
        while True:
            directory = name if index == 1 else f'{name}_{index:02d}'
            try:
                (self.root / directory).mkdir()
                break
            except FileExistsError:
                index += 1
        batch = {'directory': directory, 'started_at': started.isoformat(timespec='seconds')}
        self.prepare_model(batch, model)
        return batch

    def folder(self, batch, mode):
        if mode not in MODES:
            raise ValueError('实验链路无效')
        target = self.target_folder(batch.get('directory')) / mode
        if not target.resolve().is_relative_to(self.root.resolve()):
            raise ValueError('实验目录超出保存范围')
        return target

    def target_folder(self, target):
        batch, model = split_target(target)
        batch_folder = self.root / batch
        folder = batch_folder / 'models' / model

        if model == QWEN and not folder.exists() and any((batch_folder / mode).is_dir() for mode in MODES):
            folder = batch_folder
        if not folder.resolve().is_relative_to(self.root.resolve()):
            raise ValueError('实验目录超出保存范围')
        return folder

    def prepare_model(self, batch, model):
        target = model_target(batch['directory'], model)
        for mode in MODES:
            self.folder({'directory': target}, mode).mkdir(parents=True, exist_ok=True)
        return {**batch, 'directory': target}

    def catalog(self):
        batches = sorted((p.name for p in self.root.iterdir()
                          if p.is_dir() and BATCH_PATTERN.fullmatch(p.name)), reverse=True) if self.root.is_dir() else []
        return {batch: [
            {'id': model, 'label': spec['label'], 'target': model_target(batch, model),
             'read_only': False}
            for model, spec in MODELS_BY_ID.items()
            if any((self.target_folder(model_target(batch, model)) / mode).is_dir() for mode in MODES)
        ] for batch in batches}

    @staticmethod
    def image_target(relative):
        parts = Path(relative).parts
        if len(parts) == 3:
            batch, mode, name = parts
            target = batch
        elif len(parts) == 5 and parts[1] == 'models':
            batch, _, model, mode, name = parts
            if model not in MODELS_BY_ID:
                raise ValueError('生图模型无效')
            target = model_target(batch, model)
        else:
            raise ValueError('实验图片路径无效')
        split_target(target)
        if mode not in MODES or Path(name).suffix.lower() not in {'.png', '.jpg', '.jpeg', '.webp'}:
            raise ValueError('实验图片路径无效')
        return target, mode, name

    def clear(self, batch, mode):
        target = self.folder(batch, mode)
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        metadata = self.metadata_folder(batch, mode)
        if metadata.exists():
            shutil.rmtree(metadata)

    def metadata_folder(self, batch, mode):
        return self.folder(batch, mode).parent / '.generation' / mode

    @staticmethod
    def _hash(path):
        with path.open('rb') as file:
            return hashlib.file_digest(file, 'sha256').hexdigest()

    @staticmethod
    def _save_metadata(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f'.{uuid4().hex}.tmp')
        try:
            temporary.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def archive(self, batch, modes):
        _, model = split_target(batch['directory'])
        created = self.create(model)
        try:
            archive = self.prepare_model(created, model)
            for mode in modes:
                destination = self.folder(archive, mode)
                source = self.folder(batch, mode)
                if source.is_dir():
                    shutil.copytree(source, destination, dirs_exist_ok=True, copy_function=os.link)
                metadata = self.metadata_folder(batch, mode)
                if metadata.is_dir():
                    shutil.copytree(metadata, self.metadata_folder(archive, mode), copy_function=os.link)
        except (OSError, ValueError, TypeError):
            shutil.rmtree(self.root / created['directory'])
            raise
        return archive

    def item_ids(self, batch, mode):
        folder = self.folder(batch, mode)
        return {path.stem for path in folder.glob('*')
                if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp'}
                and path.is_file() and not re.search(r'_r[0-9]+$', path.stem)}

    def entries(self, batch, mode):
        folder = self.folder(batch, mode)
        groups = {}
        for path in sorted(folder.iterdir()) if folder.is_dir() else ():
            if path.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp') and path.is_file():
                item = re.sub(r'_r[0-9]+$', '', path.stem)
                groups.setdefault(item, []).append(path)
        return {item: self.entry(batch, mode, item, paths) for item, paths in groups.items()
                if any(path.stem == item for path in paths)}

    def entry(self, batch, mode, item_id, paths=None):
        directory = self.folder(batch, mode)
        paths = paths if paths is not None else list(directory.glob(item_id + '.*')) + list(directory.glob(item_id + '_r*'))
        versions = []
        for path in paths:
            if path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.webp'} or not path.is_file():
                continue
            index = re.fullmatch(re.escape(item_id) + r'_r([0-9]+)', path.stem)
            if path.stem == item_id or index:
                versions.append((int(index[1]) if index else float('inf'), str(path)))
        if not versions:
            return {}
        versions.sort()
        entry = {'item_id': item_id, 'status': 'done', 'image_path': versions[-1][1],
                 'versions': [{'image_path': path} for _, path in versions]}
        try:
            saved = json.loads((self.metadata_folder(batch, mode) / f'{item_id}.json').read_text(encoding='utf-8'))
            selected = Path(entry['image_path'])
            if saved['selected_sha256'] != self._hash(selected):
                return entry
            version_rows = []
            available = {Path(path).name: Path(path) for _, path in versions}
            for version in saved['versions']:
                path = available.pop(version['file'])
                if version['sha256'] != self._hash(path):
                    return entry
                version_rows.append({**version['metadata'], 'image_path': str(path)})
            if available:
                return entry
            return {**entry, **saved['entry'], 'versions': version_rows}
        except (OSError, ValueError, KeyError, TypeError):
            return entry

    def export(self, batch, mode, item_id, entry):
        if not item_id or Path(item_id).name != item_id or item_id in ('.', '..'):
            raise ValueError('实验条目编号无效')
        target = self.folder(batch, mode)
        target.mkdir(parents=True, exist_ok=True)

        recorded = entry.get('versions') or []
        versions = [version for version in recorded if version.get('accepted') is not False]
        if recorded and not versions:
            raise ValueError('没有可导出的已验收图片')
        versions = versions or [{'image_path': entry.get('image_path')}]
        selected_path = entry.get('image_path') or versions[-1].get('image_path')
        if not any(str(version.get('image_path')) == str(selected_path) for version in versions):
            raise ValueError('保留结果不在已验收版本中，禁止导出未采用候选')
        paths = []
        for index, version in enumerate(versions):
            source = Path(version.get('image_path') or '')
            if not source.is_file() or source.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp'):
                raise ValueError('待归档的实验图片不存在或格式无效')
            suffix = '' if str(source) == str(selected_path) else f'_r{index}'
            destination = target / f'{item_id}{suffix}{source.suffix.lower()}'
            paths.append((source, destination))
        staged = []
        try:
            for source, destination in paths:
                if source == destination:
                    continue
                temporary = target / f'.{uuid4().hex}.tmp'
                staged.append((temporary, destination))
                shutil.copyfile(source, temporary)
            for temporary, destination in staged:
                os.replace(temporary, destination)
        finally:
            for temporary, _ in staged:
                temporary.unlink(missing_ok=True)
        keep = {destination for _, destination in paths}
        for old in target.iterdir():
            stem = old.stem
            if ((stem == item_id or (stem.startswith(item_id + '_r') and stem[len(item_id) + 2:].isdigit()))
                    and old not in keep and old.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp')):
                old.unlink()
        if any(version.keys() - {'image_path'} for version in versions) or entry.get('run_id'):
            fields = ('generation_model', 'run_id', 'seconds', 'finished_at', 'references', 'prompt')
            version_fields = ('generation_model', 'stage', 'round', 'accepted', 'created_at', 'evaluation',
                              'issue_ids', 'quality_guard', 'base_mode', 'base_run_id')
            self._save_metadata(self.metadata_folder(batch, mode) / f'{item_id}.json', {
                'selected_sha256': self._hash(next(destination for source, destination in paths
                                                  if str(source) == str(selected_path))),
                'entry': {key: entry[key] for key in fields if key in entry},
                'versions': [{'file': destination.name, 'sha256': self._hash(destination),
                              'metadata': {key: version[key] for key in version_fields if key in version}}
                             for version, (_, destination) in zip(versions, paths)],
            })
