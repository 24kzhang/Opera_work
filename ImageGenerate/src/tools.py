from __future__ import annotations

import copy
import time
from threading import RLock
from uuid import uuid4

class FlowError(RuntimeError):
    code = 'flow_failed'

class ToolSession:
    def __init__(self, engine, prompt, mode, options, *, generate=None, restored=None, cancelled=None):
        self.id = 'flow-' + uuid4().hex
        self.engine, self.prompt, self.mode = engine, prompt, mode
        self.options = copy.deepcopy(options)
        self.generate, self.cancelled = generate, cancelled or (lambda: False)
        self.lock = RLock()
        self.trace = []
        self.result = copy.deepcopy(restored)
        self.analysis = self.result['analysis'] if self.result else None
        self.bundle_id = (self.result['reference_bundle'].get('bundle_id') or 'bundle-' + uuid4().hex) if self.result else None
        self.validated = False
        self.generation_started = False
        self.generated = None

    def call(self, name, args):
        with self.lock:
            if self.cancelled():
                raise FlowError('任务已取消')
            if name not in {'validate_bundle', 'generate_image'} or (name == 'generate_image' and self.generate is None):
                raise FlowError('阶段未启用')
            if not isinstance(args, dict) or set(args) != {'bundle_id'}:
                raise FlowError('阶段参数不符合约定')
            if self.result is None or args['bundle_id'] != self.bundle_id:
                raise FlowError('参考包编号无效或尚未完成检索')
            start = time.monotonic()
            event = {'tool': name, 'status': 'running'}
            self.trace.append(event)
            try:
                if name == 'validate_bundle':
                    validation = self.engine.validate_bundle(self.result['reference_bundle'], self.analysis)
                    self.result['validation'] = validation
                    self.validated = bool(validation.get('valid'))
                    if not self.validated:
                        raise FlowError('参考包未通过校验，禁止生图')
                    result = {'bundle_id': self.bundle_id, **validation}
                else:
                    if not self.validated:
                        raise FlowError('必须先校验参考包')
                    if not self.generation_started:
                        self.generation_started = True
                        self.generated = self.generate(self.result)
                    result = {'status': 'completed' if self.generated is not None else 'submitted_unknown', 'image': self.generated}
                event['status'] = 'completed'
                return result
            except Exception as error:
                event.update(status='failed', error_type=type(error).__name__)
                raise
            finally:
                event['seconds'] = round(time.monotonic() - start, 3)
