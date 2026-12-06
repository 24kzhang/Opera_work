from contextlib import ExitStack
from io import BytesIO
from urllib.parse import urljoin, urlsplit

import requests
from PIL import Image, ImageOps
from settings import MODELS

import image_channels


def _post(base, parameters, files, on_submit):
    if on_submit:
        on_submit()
    for entry in files:
        entry[1][1].seek(0)
    if files:
        return requests.post(base + '/api/edit', data=parameters, files=files,
                             timeout=MODELS['local_image_timeout'])
    return requests.post(base + '/api/generate',
                         json={**parameters, 'width': MODELS['local_width'],
                               'height': MODELS['local_height']},
                         timeout=MODELS['local_image_timeout'])


def generate(instruction, references, on_submit=None):
    instruction += '\n成品复核硬约束：全图和服装表面禁止汉字、字母、数字及仿写字符；衣带、衣料上的装饰只能是非文字线条或纯粹纹样，不能呈现文字状构形。'
    if len(instruction) > 4000:
        raise ValueError("完整需求和参考标注超过本地模型 4000 字符限制；请减少参考项或缩短提示词")
    width, height = MODELS['local_width'], MODELS['local_height']
    default_base = MODELS['local_image_url'].rstrip('/')
    parameters = {'prompt': instruction, 'steps': MODELS['local_steps'], 'guidance_scale': MODELS['local_guidance']}
    if len(references) > 10:
        raise ValueError('本地模型最多支持 10 张参考图')
    order = image_channels.candidates(default_base)
    last_error = None
    response = None
    base = default_base
    with ExitStack() as stack:
        files = []
        for index, reference in enumerate(references):
            with Image.open(reference['resolved_path']) as image:
                canvas = ImageOps.pad(image.convert('RGB'), (width, height), method=Image.Resampling.LANCZOS, color='#eeeeee')
                buffer = stack.enter_context(BytesIO())
                canvas.save(buffer, format='PNG')
                buffer.seek(0)
                files.append(('image', (f'ref_{index + 1}.png', buffer, 'image/png')))
        for cid in order:
            base = image_channels.base_url(cid) or default_base
            try:
                response = _post(base, parameters, files, on_submit)
            except requests.Timeout as error:
                pending = RuntimeError('本地生图请求结果待确认，请勿自动重复提交')
                pending.code = 'submitted_unknown'
                raise pending from error
            except requests.ConnectionError as error:
                image_channels.note_failure(cid, f"{type(error).__name__}: {error}")
                last_error = error
                continue
            if response.ok:
                image_channels.note_success(cid)
                break
            status = response.status_code
            if status == 429 or 500 <= status < 600:
                image_channels.note_failure(cid, f"HTTP {status}")
                last_error = RuntimeError(f"生图实例 {image_channels.base_url(cid)} 返回 HTTP {status}")
                continue
            from gen_photo import GenerationAPIError
            raise GenerationAPIError(response)
    if response is None:
        raise RuntimeError(f"所有生图实例都不可用：{last_error}")
    payload = response.json()
    url = payload.get('url')
    if not isinstance(url, str) or not url:
        raise RuntimeError('本地生图接口未返回图片地址')
    target = urljoin(base + '/', url)
    if urlsplit(target).netloc != urlsplit(base).netloc:
        raise RuntimeError('本地生图产物地址与模型服务不一致')
    download = requests.get(target, timeout=120)
    download.raise_for_status()
    with Image.open(BytesIO(download.content)) as picture:
        picture.verify()
    return download.content, {'id': payload.get('id'), 'seed': payload.get('seed'),
        'width': payload.get('width', width), 'height': payload.get('height', height),
        'reference_transform': '等比缩放并留白，所有已审核像素均保留', 'url': target,
        'instance': image_channels.match(target) or image_channels.match(base)}
