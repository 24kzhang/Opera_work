from __future__ import annotations

import copy
import hashlib
import re

VERSION = 'prompt-visual-contract-v1'
FIELDS = {
    '行当大类': 'role_category', '行当细分': 'role_subtype',
    '年龄': 'age_group', '性别': 'gender', '人物类型': 'character_type', '体型': 'body_type',
    '服装形制': 'costume_type', '服装正式度': 'costume_formality',
    '服装主色': 'costume_color_primary', '服装辅色': 'costume_color_secondary',
    '服装纹样': 'costume_pattern', '服装配饰': 'costume_accessories',
    '头饰形制': 'headdress_type', '头饰颜色': 'headdress_color', '头饰装饰': 'headdress_decoration',
    '妆容类型': 'makeup_type', '脸谱谱式': 'face_pattern', '脸部主色': 'face_color',
    '髯口形制': 'beard_type',
}
EXCLUDED = {'character', 'opera', 'dynasty', 'character_type', 'props_normalized', 'props', 'prop'}
UNIFORM = {
    'view-consistency': '同一人物，正侧背衣帽、妆容、髯口及饰物结构对应；遮挡不算缺失',
    'view-composition': '正面、左侧面、背面三个全身视角，冠帽翎子至鞋底完整入画',
    'view-empty-hands': '自然站立，双手空手；袖中或遮挡但未见道具不算持物',
    'view-background': '纯净浅色背景，无文字标签、额外人物、拼贴边框',
    'view-anatomy': '人体完整、连接自然，无断肢、融合、额外肢体或明显手部畸形',
}


def requirements_from_prompt(prompt, analysis):
    old = [r for r in analysis.get('requirements', []) if isinstance(r, dict)]
    rows, covered = [], set()
    pattern = r'(' + '|'.join(map(re.escape, FIELDS)) + r')(?:为|是|[：:])([^，,；;。\n]+)'
    for match in re.finditer(pattern, prompt):
        label, literal = match.group(1), match.group(2).strip()
        attribute = FIELDS[label]
        source = match.group(0)
        previous = next((r for r in old if r.get('attribute') == attribute and r.get('source') == source), {})
        rid = previous.get('id') or 'literal-' + hashlib.sha256(source.encode('utf-8')).hexdigest()[:12]
        rows.append({'id': rid, 'attribute': attribute, 'attribute_label': label, 'source': source,
                     'values': [v.strip() for v in re.split(r'[、/]', literal) if v.strip()],
                     'polarity': 'positive', 'origin': 'original_prompt'})
        covered.add(attribute)
    for requirement in old:
        source = requirement.get('source')
        if (requirement.get('attribute') in covered or not isinstance(source, str)
                or not source.strip() or source not in prompt):
            continue
        row = copy.deepcopy(requirement)
        row['origin'] = 'anchored_original_prompt'
        rows.append(row)
    return [r for r in rows if r.get('attribute') not in EXCLUDED]


def contract(prompt, analysis):
    return {'version': VERSION, 'prompt': prompt,
            'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
            'requirements': requirements_from_prompt(prompt, analysis), 'uniform': dict(UNIFORM)}


def has_uncertain_observation(observed):
    pieces = [re.sub(r'^(正面|侧面|背面)[：:]', '', part).strip()
              for part in re.split(r'[；;]', observed or '')]
    return not any(part and not any(word in part for word in
               ('不可见', '无法确认', '无法判断', '看不清', '未能明确判断', '不确定', '未知')) for part in pieces)


def target_instruction(requirement):
    source = requirement['source']
    if requirement.get('polarity') == 'negative':
        return '只修复该区域，使图片满足原文禁止要求：' + source
    return '只修复该区域，使图片准确满足原文：' + source + '；其余属性保持原样'


def shape_conflict_supported(requirement, observed):
    if requirement.get('attribute') != 'headdress_type' or '毡帽' not in (requirement.get('values') or []):
        return True
    return any(feature in observed for feature in (
        '金属冠架', '金属骨架', '甲片盔体', '硬壳反光', '高耸多层冠架',
        '左右伸出的帽翅', '两侧伸出的帽翅', '双侧展开的帽翅'))


def pattern_conflict_supported(requirement, observed):
    if (requirement.get('attribute') != 'costume_pattern' or '素面' not in (requirement.get('values') or [])
            or requirement.get('polarity') == 'negative'):
        return True
    edges = any(word in observed for word in ('镶边', '侧缝', '侧边', '衣缘', '领边', '下摆边', '窄边', '袖边'))
    body = any(word in observed for word in ('衣身主体布满', '衣身大面积', '前胸大片', '胸腹大片', '袍身通体', '整片衣身'))
    return not edges or body


def color_family(value):
    value = str(value).strip().replace('色', '')
    aliases = {'藏青': '蓝', '靛青': '蓝', '靛': '蓝', '青蓝': '蓝', '天蓝': '蓝',
               '湖蓝': '蓝', '宝蓝': '蓝', '粉红': '粉', '玫红': '红', '朱红': '红',
               '橙金': '金', '金黄': '黄', '银白': '白', '墨绿': '绿'}
    if value in aliases:
        return aliases[value]
    value = re.sub(r'^(偏|浅|深|淡|暗|亮|正|大红|鲜)', '', value)
    return aliases.get(value, value)


def color_conflict_supported(requirement, facts):
    targets = {color_family(v) for v in requirement.get('values', [])}
    if not targets or targets & {'混合', '混合色', '多', '彩', '不限'}:
        return False
    colors = []
    for fact in facts:
        if not isinstance(fact, dict) or not fact.get('region') or not fact.get('view'):
            continue
        value = fact.get('color')
        if not isinstance(value, str) or not value.strip() or any(word in value for word in
                    ('不可见', '看不清', '无法', '未知', '不确定')):
            continue
        region = str(fact['region'])
        attr = requirement.get('attribute')
        if attr == 'headdress_color' and any(w in region for w in ('绒球', '珠串', '流苏', '点翠')):
            continue
        if attr == 'costume_color_primary' and any(w in region for w in ('镶边', '辅边', '纹样', '花纹', '绣线')):
            continue
        colors.append(color_family(value))
    if requirement.get('polarity') == 'negative':
        return any(c in targets for c in colors)
    base = {'红', '黄', '蓝', '绿', '白', '黑', '金', '银', '紫', '粉', '橙', '灰', '棕', '褐', '青'}
    return any(c in base and c not in targets for c in colors)
