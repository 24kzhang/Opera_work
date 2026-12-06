from pathlib import Path
import hashlib
import json
import os
import shutil
from uuid import uuid4

from batch import BatchStore, MODES


def runtime_dir(root):
    key = hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:16]
    path = Path('/dev/shm') / ('kg2-ablation-' + str(os.getuid()) + '-' + key)
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def source_dataset(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    items = [dict(item, ablation={}) for item in value.get('items', []) if item.get('id') and item.get('prompt')]
    return {'source_path': str(path), 'items': items, 'counts': {'total': len(items),
            'named': sum(i.get('kind') == 'named' for i in items),
            'unnamed': sum(i.get('kind') == 'unnamed' for i in items)}}


def retrieval_assets(generated):
    return Path(generated).resolve().parent / 'ablation' / 'retrieval_assets'


class RetrievalResults:

    def __init__(self, root, transient, dataset_root):
        self.root = root / 'retrieval_results'
        self.assets = root / 'retrieval_assets'
        self.transient = transient / 'references'
        self.dataset_root = Path(dataset_root).resolve()

    def directory(self, source):
        key = hashlib.sha256(str(Path(source).resolve()).encode()).hexdigest()
        return self.root / key

    def path(self, source, item_id):
        return self.directory(source) / (hashlib.sha256(item_id.encode()).hexdigest() + '.json')

    def save(self, source, item_id, prompt, analysis, bundle):
        references = []
        for ref in bundle.get('references') or []:
            keys = ('order', 'purpose', 'path', 'source_path', 'source_image', 'image_hash', 'use_for',
                    'feature_regions', 'ignore', 'matched_requirements', 'missing_requirements',
                    'evidence_level', 'identity_bbox', 'reference_scope', 'conflicts')
            entry = {key: ref[key] for key in keys if key in ref}
            path = (self.dataset_root / ref.get('path', '')).resolve()
            if not path.is_file() or not (path.is_relative_to(self.dataset_root)
                                         or path.is_relative_to(self.transient)
                                         or path.is_relative_to(self.assets)):
                raise ValueError('检索结果的参考图不存在或路径无效')
            if path.is_relative_to(self.transient):
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if ref.get('image_hash') and digest != ref['image_hash']:
                    raise ValueError('检索结果的参考图内容发生变化')
                self.assets.mkdir(parents=True, exist_ok=True)
                target = self.assets / (digest + '.png')
                if not target.is_file():
                    temporary = target.with_suffix('.' + uuid4().hex + '.tmp')
                    try:
                        shutil.copyfile(path, temporary)
                        os.replace(temporary, target)
                    finally:
                        temporary.unlink(missing_ok=True)
                entry.update(path=str(target), image_hash=digest)
            references.append(entry)
        analysis_keys = ('character', 'opera', 'role_category', 'role_subtype', 'gender',
                         'age_group', 'body_type', 'requirements', 'unmapped_values')
        bundle_keys = ('version', 'coverage', 'grounding_status', 'generation_mode', 'generation_note',
                       'visual_warnings', 'relaxed_constraints', 'conflicts', 'selection_basis')
        value = {
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
            'analysis': {key: analysis[key] for key in analysis_keys if key in analysis},
            'reference_bundle': {**{key: bundle[key] for key in bundle_keys if key in bundle},
                                 'references': references, 'reference_count': len(references)},
        }
        path = self.path(source, item_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
        temporary.replace(path)
        return value

    def load(self, source, item_id, prompt):
        try:
            value = json.loads(self.path(source, item_id).read_text(encoding='utf-8'))
            if value['prompt_sha256'] != hashlib.sha256(prompt.encode()).hexdigest():
                return None
            for ref in value['reference_bundle']['references']:
                path = (self.dataset_root / ref['path']).resolve()
                if not path.is_file() or not (path.is_relative_to(self.dataset_root) or path.is_relative_to(self.assets)):
                    return None
            return value
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def clear(self, source):
        folder = self.directory(source)
        if folder.exists():
            shutil.rmtree(folder)


def is_result_path(path):
    from settings import BASE_DIR
    try:
        relative = path.resolve().relative_to((Path(BASE_DIR) / 'evaluation').resolve())
        BatchStore.image_target(relative)
    except ValueError:
        return False
    return True


def restore_results(service):
    batch = service._target_batch()
    name = batch.get('directory')
    if not name:
        return
    for mode in MODES:
        exp = service.state['experiments'][mode]
        expected = {item['id'] for item in (service.dataset or {}).get('items', [])}
        failed = {key: entry for key, entry in exp['items'].items()
                  if entry.get('status') == 'failed' and (not expected or key in expected)}
        exp['items'] = {**failed, **{key: entry for key, entry in service.batches.entries(batch, mode).items()
                                   if not expected or key in expected}}
        if exp['items']:
            complete = service.dataset and len(exp['items']) >= len(service.dataset['items'])
            exp.update(batch_id=name, status='completed' if complete else 'paused')


def is_work_image(path):
    from settings import BASE_DIR
    transient = runtime_dir(Path(BASE_DIR))
    return (path.is_relative_to(transient) and len(path.relative_to(transient).parts) == 2
            and path.relative_to(transient).parts[0].startswith('images-'))
