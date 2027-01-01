"""Expand a digest-pinned video fallback only when the merged path is inactive."""
import copy, hashlib, json
PIN = '6274ce93827a169ed79051489ea8099b935271f424d583b7d3c5c735a6bb3056'

def _scope_spoken_guide(z):
    if z['933900003']['inputs']['values.b'] != ['933900001', 0]:
        raise RuntimeError('UNEXPECTED_GUIDE_GATE')
    if z['933900005']['inputs'] != dict(boolean=['933900003', 2], on_false=['97020064', 0], on_true=['933900006', 0]):
        raise RuntimeError('UNEXPECTED_GUIDE_SWITCH')

    def add(i, tmp, **kw):
        k = str(943142000 + i)
        if k in z:
            raise RuntimeError('GUIDE_KEY_COLLISION')
        v = z[k] = copy.deepcopy(z[tmp])
        v['inputs'].update(kw)
        return [k, 2 if tmp == '933900003' else 0]
    old = z['933900001']['inputs']['regex_pattern']
    relaxed = old.replace('voice[- ]over|off[- ]screen|', '').replace('|画外音|旁白', '')
    deny = '(?!.*(?:<Audio (?!1>)|<Subject (?!1>)|<Scene |original recording playback|passthrough|original sound|原声直通|对唱|合唱|画中画|分屏|montage|flashback|split[- ]screen|multiple speakers|<d>[^<>]*<d>))'
    mixed = relaxed + '(?=.{1,24000}\\Z)' + deny + '(?=.*(?:off[- ]screen|voice[- ]over|画外音|旁白))(?=.*\\[Shot\\s+2\\])'
    mixed = mixed.replace('(?=.*\\[Shot\\s+2\\])', '(?=.*\\[Shot\\s+1\\])(?=.*\\[Shot\\s+2\\])(?!.*<d>[^<>]*(?:off[- ]screen|voice[- ]over|画外音|旁白)[^<>]*</d>)')
    match = add(1, '933900001', regex_pattern=mixed)
    eligible = add(2, '933900003', **{'values.b': match})
    prompt = add(3, '999210044', key='prompt')
    local = '(?is)\\A(?=.{1,24000}\\Z)(?!.*(?:off[- ]?screen|voice[- ]?over|旁白|画外音|narrat|only hands|hands?[- ]only|no person|no face|out of frame|back to camera|face hidden|no talking|without speech|no speech|no dialogue|mouth closed|closed mouth|silently|without talking|only the product|back view|rear view|turned away|product detail shot|closed lips|do not speak|不张嘴|闭口|只拍商品|不露脸|无人|静默|只露手|不说话|背对|<Subject (?!1>)|<d>.*<d>))(?=.*(?:\\b(?:host|presenter|speaker|man|woman|person|he|she)\\b|主持人|主播|人物)[^<>\\r\\n]{0,150}(?:stands|is inside|looks|returns|faces|facing|camera|站在|看向|面对))(?=.*<Subject 1>[ \\t]*(?:\\(S1\\)[ \\t]*)?(?:speaks?|says?|说|口播)[^<>\\r\\n]{0,100}[:：][ \\t]*<d>[^<>\\r\\n]+</d>)'
    direct = add(4, '933900001', string=prompt, regex_pattern=local)
    no = ['97020064', 0]

    def gate(i, cond, yes):
        return add(i, '933900005', boolean=cond, on_true=yes, on_false=no)
    guarded = gate(5, direct, ['933900004', 2])
    mapped = gate(6, ['999210029', 2], guarded)
    single = gate(7, eligible, mapped)
    z['933900005']['inputs']['on_false'] = add(8, '933900005', boolean=['933900001', 0], on_true=no, on_false=single)
    return z


class PPCFixedLazyVideo8:
    _plan_digest = PIN
    CATEGORY = 'PPC/Video'
    FUNCTION = 'expand'
    RETURN_TYPES = ('VIDEO',)

    @classmethod
    def INPUT_TYPES(cls):
        optional = {'protect_shot_scene': ('BOOLEAN', {'default': False}),
                    'scope_spoken_guide': ('BOOLEAN', {'default': False}),
                    'respect_caption_mode': ('BOOLEAN', {'default': False}),
                    'isolate_hand_inserts': ('BOOLEAN', {'default': False})}
        if cls is PPCFixedLazyVideo8:
            optional['bind_spoken_blocks'] = ('BOOLEAN', {'default': False})
        return {'optional': optional, 'required': {'merged': ('BOOLEAN',), 'plan': ('STRING', {'multiline': True}), **{'flag%d' % i: ('BOOLEAN',) for i in range(7)}}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')

    def expand(self, merged, plan, **flags):
        if merged is not False or hashlib.sha256(plan.encode()).hexdigest() != self._plan_digest:
            raise RuntimeError('PRIVATE_PLAN_GUARD')
        from comfy_execution.graph_utils import GraphBuilder
        spec = json.loads(plan)
        opts = {tuple(edge): flags['flag%d' % i] for i, edge in enumerate(spec['controls']) if type(flags.get('flag%d' % i)) is bool}
        src = spec['nodes']
        if flags.get('protect_shot_scene') is True and self._plan_digest == PIN:
            for k in ('982083099', '887900161'):
                u = src[k]['inputs']
                if src[k]['class_type'] != 'StringFormat' or not u['f_string'].startswith('{{"count":'):
                    raise RuntimeError('UNEXPECTED_SCENE_FORMAT')
                u['f_string'] = '{{"scene_contract":"local_framing_v1",' + u['f_string'][2:]
        if flags.get('scope_spoken_guide') is True and self._plan_digest == PIN:
            _scope_spoken_guide(src)
        if (flags.get('respect_caption_mode') is True and self._plan_digest == PIN
                and type(opts.get(('999310113', 0))) is bool):
            mode = 'audio_only_v1' if opts[('999310113', 0)] else 'authored_v1'
            for key in ('982083099', '887900161'):
                node = src[key]
                fmt = node['inputs']['f_string']
                if node['class_type'] != 'StringFormat' or not fmt.startswith(('{{"count":', '{{"scene_contract":')):
                    raise RuntimeError('UNEXPECTED_CAPTION_FORMAT')
                node['inputs']['f_string'] = '{{"caption_contract":"' + mode + '",' + fmt[2:]
        if (flags.get('isolate_hand_inserts') is True and flags.get('protect_shot_scene') is True
                and self._plan_digest == PIN):
            for key in ('982083099', '887900161'):
                node = src[key]
                fmt = node['inputs']['f_string']
                if node['class_type'] != 'StringFormat' or not fmt.startswith(('{{"scene_contract":', '{{"caption_contract":')):
                    raise RuntimeError('UNEXPECTED_HAND_FORMAT')
                node['inputs']['f_string'] = '{{"hand_contract":"hands_only_v1",' + fmt[2:]
        if self._plan_digest == PIN and flags.get('bind_spoken_blocks') is True and flags.get('flag1') is True:
            from .spoken_blocks import patch_fallback
            src = patch_fallback(src)
            if (all(flags.get('flag%d'%j) is x for j,x in enumerate((True,True,False,True,True,True,False))) and
                    not any(flags.get(k) for k in ('protect_shot_scene','respect_caption_mode','isolate_hand_inserts','scope_spoken_guide'))):
                from .spoken_blocks import attach_checked_scene
                src = attach_checked_scene(src)
        pending = [spec['root']]
        selected = {}
        while pending:
            k = pending.pop()
            if k in selected or k not in src:
                continue
            n = src[k]
            p = n['inputs']
            selected[k] = n
            if n['class_type'] == 'easy ifElse' and isinstance(p.get('boolean'), list):
                flag = opts.get(tuple(p['boolean']))
                if flag is not None:
                    link = p['on_true' if flag else 'on_false']
                    if isinstance(link, list):
                        p['on_true'] = p['on_false'] = link
            pending.extend((x[0] for x in p.values() if isinstance(x, list)))
        graph = GraphBuilder()
        nodes = {k: graph.node(i['class_type'], id=k) for k, i in selected.items()}
        for k, i in selected.items():
            for name, x in i['inputs'].items():
                if isinstance(x, list) and x[0] in nodes:
                    x = nodes[x[0]].out(x[1])
                nodes[k].set_input(name, x)
        return {'result': (nodes[spec['root']].out(0),), 'expand': graph.finalize()}


class PPCFixedLazyVideo13(PPCFixedLazyVideo8):
    """Separate plan for silent inserts and fixed-camera returns."""
    _plan_digest = '42fbce12a234db884117e4c79da9902b8d320f171b5626269f76cb1f1993b8dc'


NODE_CLASS_MAPPINGS = {
    'PPCFixedLazyVideo8': PPCFixedLazyVideo8,
    'PPCFixedLazyVideo13': PPCFixedLazyVideo13,
}
