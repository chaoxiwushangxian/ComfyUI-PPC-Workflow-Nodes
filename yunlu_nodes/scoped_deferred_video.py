"""Delay exact, approved, closed subgraphs inside the validated video route."""
import hashlib
import json
from .fixed_lazy_video import PPCFixedLazyVideo8
from . import deferred_hold_plan as hold
from . import deferred_room_mix as room


def _link(v):
    return type(v) is list and len(v) == 2 and type(v[0]) is str and type(v[1]) is int


def _match(graph, root, spec):
    forward, back, ports = {}, {}, {}
    def visit(local, actual):
        if local.startswith('$'):
            return ports.setdefault(local[1:], actual) == actual
        key = actual[0]
        if local in forward:
            return forward[local] == key
        if key in back or key not in graph:
            return False
        a, b = spec['nodes'][local], graph[key]
        if a['class_type'] != b['class_type'] or a['inputs'].keys() != b['inputs'].keys():
            return False
        forward[local], back[key] = key, local
        for field, v in a['inputs'].items():
            arg = b['inputs'][field]
            if _link(v):
                if not _link(arg) or (not v[0].startswith('$') and v[1] != arg[1]):
                    return False
                if not visit(v[0], arg):
                    return False
            elif type(arg) != type(v) or arg != v:
                return False
        return True
    if not visit(spec['root'], [root, 0]) or len(forward) != len(spec['nodes']):
        return None
    if any(v[0] in back for v in ports.values()):
        return None
    for key, existing in graph.items():
        if key in back:
            continue
        for arg in existing['inputs'].values():
            if _link(arg) and arg[0] in back and arg != [root, 0]:
                return None
    return forward, ports


def _delay(graph, protected, encoded, module, cls):
    if not isinstance(encoded, str) or hashlib.sha256(encoded.encode()).hexdigest() != module._PLAN_SHA256:
        raise ValueError('Expected approved branch')
    spec = json.loads(encoded)
    kind = spec['nodes'][spec['root']]['class_type']
    candidates = []
    for key, node in graph.items():
        if node['class_type'] != kind:
            continue
        hit = _match(graph, key, spec)
        if hit and not protected.intersection(hit[0].values()):
            candidates.append((key, hit))
    if len(candidates) != 1:
        return graph
    key, (mapping, ports) = candidates[0]
    if set(ports) | {'plan'} != set(cls.INPUT_TYPES()['required']):
        return graph
    skip = set(mapping.values())
    changed = {k:n for k,n in graph.items() if k not in skip}
    changed[key] = dict(class_type=cls.__name__, inputs=dict(plan=encoded, **ports))
    return changed


def _pack_literals(graph, protected, typed=False):
    """Only transform the closed reference paths of the approved plan. Preserve all other slot users."""
    refs = [k for k, n in graph.items() if k.split('.')[-1] == '136'
            and n['class_type'] == 'MiniMaxH3ReferenceToVideo']
    if len(refs) != 1:
        return graph
    root = refs[0]
    def key(i):
        return root[:-3] + str(i)
    def link(i, port=0):
        return [key(i), port]
    def expect(i, kind, inputs=None):
        node = graph[key(i)]
        if node['class_type'] != kind or (inputs is not None and node['inputs'] != inputs):
            raise ValueError('unexpected slot path')
        return node['inputs']
    target = key(95630276)
    if target in graph or root in protected:
        return graph
    drop = set()
    consumer = dict(graph[root]['inputs'])
    opts = {}
    try:
        for j in range(9):
            slot = 'ref_images.ref_image_' + str(j)
            h = 95630100 + 10*j
            if consumer.get(slot) != link(h+6):
                return graph
            src = link(500131+j)
            body = expect(410201+j, 'easy anythingIndexSwitch')
            images = {'value'+str(i): body['value'+str(i)] for i in range(10)}
            if not j:
                opts.update(images, cropped=link(500114), scene=link(95630000))
            if any(opts[k] != v for k,v in images.items()) or body != dict(images,index=link(410101+j)):
                return graph
            expect(500131+j, 'easy ifElse', dict(boolean=link(500121+j), on_false=link(410201+j), on_true=link(500114)))
            expect(h, 'GetImageSize', dict(image=src))
            expect(h+1,'ImageScale', dict(image=link(95630000),crop='center',upscale_method='lanczos',width=link(h),height=link(h,1)))
            expect(h+2,'RMBG', dict(image=src,mask_offset=0,invert_output=False,background_color='#222222',background='Alpha',process_res=1024,model='RMBG-2.0',refine_foreground=False,sensitivity=1,mask_blur=0))
            expect(h+3,'ImageCompositeMasked',dict(destination=link(h+1),source=src,x=0,y=0,resize_source=False,mask=link(h+2,1)))
            expect(h+6,'easy ifElse',dict(boolean=link(h+5),on_true=link(h+3),on_false=src))
            for name,i in (('position',410101+j),('crop',500121+j),('compose',h+5)):
                opts[name+str(j)] = link(i)
            drop.update(key(h+i) for i in (1,2,3,6))
            consumer[slot] = [target, j]
        if drop.intersection(protected):
            return graph
        out = {k:n for k,n in graph.items() if k not in drop}
        out[root] = {**graph[root], 'inputs':consumer}
        out[target] = dict(class_type='PPCReferenceSlotBatch',inputs=opts)
        if any(_link(edge) and edge[0] in drop for n in out.values() for edge in n['inputs'].values()):
            return graph
        if not typed:
            return out
        # Require the full shared schema. Unrelated reads, including the optional 'text' field, keep the old JSON reader.
        raw = expect(500117,'LoadJsonFromText')
        if raw != {'data':link(991129223)} or expect(991129223,'PPCShotReferenceSceneRoute').get('scene_condition_contract') is not True:
            return out
        names = ['prompt'] + ['route_slot_'+str(i+1) for i in range(9)] + ['route_audio_slot_'+str(i+1) for i in range(3)]
        names += ['scene_condition_slot','authored_insert_slot'] + ['crop_'+str(i+1) for i in range(9)]
        names += ['compose_scene_'+str(i+1) for i in range(9)] + ['authored_insert_needs_labels','authored_insert_enabled']
        ports = {}
        for k,n in out.items():
            a = n['inputs']
            if a.get('json') == link(500117) and a.get('key') in names:
                idx = names.index(a['key'])
                kind = 'GetTextFromJson' if idx == 0 else ('GetIntFromJson' if idx < 15 else 'GetBoolFromJson')
                if n['class_type'] != kind or k in protected or set(a) != {'json','key'}:
                    return out
                ports[k] = idx
        new_id = key(95630277)
        if set(ports.values()) != set(range(35)) or len(ports)!=35 or new_id in out:
            return out
        folded = {}
        for k,n in out.items():
            if k in ports:
                continue
            args = dict(n['inputs'])
            for field,v in args.items():
                if _link(v) and v[0] in ports:
                    if v[1] != 0:
                        return out
                    args[field] = [new_id,ports[v[0]]]
            folded[k] = {**n,'inputs':args} if args != n['inputs'] else n
        folded[new_id] = dict(class_type='PPCTypedFields',inputs=dict(data=raw['data'],names=json.dumps(names)))
        if key(500117) not in protected and not any(_link(x) and x[0]==key(500117) for n in folded.values()for x in n['inputs'].values()):
            folded.pop(key(500117))
        return folded
    except (KeyError,ValueError,TypeError):
        return graph


class PPCScopedDeferredVideoV1(PPCFixedLazyVideo8):
    """Use the existing guarded expansion, then factor closed, identical DAGs only."""
    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        fields = {k: ('STRING', {'multiline': True, 'dynamicPrompts': False})
                  for k in ('room_plan', 'hold_plan')}
        optional = {**schema.get("optional", {}), "pack_references": ("BOOLEAN", {"default": False}), "pack_fields": ("BOOLEAN", {"default": False}), "reuse_strict_dual": ("BOOLEAN", {"default":False})}
        optional["reuse_dual_decode"] = ("BOOLEAN", {"default": False})
        optional["reuse_person_on_continuous"] = ("BOOLEAN", {"default": False})
        optional["reuse_continuous_pictures"] = ("BOOLEAN", {"default": False})
        optional['bind_spoken_blocks'] = ('BOOLEAN', {'default': False})
        optional["isolate_quiet_timbre"] = ("BOOLEAN", {"default": False})
        optional["separate_spoken_text"] = ("BOOLEAN", {"default": False})
        optional["respect_fixed_location"] = ("BOOLEAN", {"default": False})
        return {**schema, 'required': {**schema['required'], **fields}, 'optional': optional}

    def expand(self, merged, plan, room_plan, hold_plan, reuse_strict_dual=False, pack_references=False, pack_fields=False,
               reuse_dual_decode=False, reuse_person_on_continuous=False, reuse_continuous_pictures=False, isolate_quiet_timbre=False, separate_spoken_text=False, respect_fixed_location=False, **flags):
        result = super().expand(merged, plan, **flags)
        protected = {v[0] for v in result['result'] if _link(v)}
        selected = _delay(result['expand'], protected, room_plan, room, room.PPCDeferredRoomMix)
        selected = _delay(selected, protected, hold_plan, hold, hold.PPCDeferredHoldPlan)
        if reuse_strict_dual is True:
            selected = _reuse_visual(selected)
        elif reuse_dual_decode is True:
            original = selected
            selected = _reuse_visual(selected, decode_only=True)
            # The caller proves a single continuous fixed take, no external audio,
            # no product file, no second scene. Never change explicit timbre routing.
            if (reuse_person_on_continuous is True and isolate_quiet_timbre is False
                    and selected is not original):
                hits = [k for k,n in selected.items() if n["class_type"] == "PPCRefModDualReuseV1"]
                if len(hits) == 1:
                    k = hits[0]
                    selected = {**selected, k: {**selected[k], "class_type": "PPCRefModPersonReuseV1"}}
                    if reuse_continuous_pictures is True:
                        selected = _cache_continuous_images(selected, k)
        if pack_references is True:
            selected = _pack_literals(selected, protected, typed=pack_fields is True)
        if isolate_quiet_timbre is True:
            # Only tag the immutable native plan builder. Leave subtype schemas,
            # inherited renderers, and explicit remapped references unchanged.
            hits = [key for key, n in selected.items() if n["class_type"] == "PPCRefModMultiWindow"]
            native = [k for k, n in selected.items() if k.rsplit(".",1)[-1] == "982083099" and n["class_type"] == "StringFormat"]
            if len(hits) == len(native) == 1:
                key = native[0]
                n = selected[key]
                fmt = n["inputs"].get("f_string")
                if fmt == '{{"count":{a},"segments":[{b}]}}':
                    tagged = '{{"isolate_quiet_timbre":true,' + fmt[2:]
                    selected = {**selected, key: {**n, "inputs": dict(n["inputs"], f_string=tagged)}}
        if separate_spoken_text is True or respect_fixed_location is True:
            # Modify only the opt-in consumers. Preserve frozen branch plans and all existing edges.
            allowed = {"PPCRefModSingle", "PPCRefModMultiWindow", "PPCRefModDualReuseV1",
                       "PPCRefModPersonReuseV1", "PPCRefModShotScopeV1"}
            selected = {
                k: {**n, "inputs": {**n["inputs"],
                    **({"separate_spoken_text": True} if separate_spoken_text is True else {}),
                    **({"respect_fixed_location": True} if respect_fixed_location is True and n["class_type"] != "PPCRefModSingle" else {})}}
                if n["class_type"] in allowed and "use_character" in n["inputs"] else n
                for k, n in selected.items()
            }
        return {**result, 'expand': selected}


def _reuse_visual(graph, *, decode_only=False):
    # Keep the existing visual role route separate from exact decode reuse.
    keys = [k for k,n in graph.items() if n['class_type'] == 'PPCRefModMultiWindow']
    if len(keys) != 1:
        return graph
    k = keys[0]
    original = graph[k]
    ins = original['inputs']
    if not all(_link(ins.get(f)) for f in ('authored_prompt', 'use_character', 'use_product',
                                              'window_count', 'plan_json', 'vae', 'empty_image_sentinel')):
        return graph
    kind = 'PPCRefModDualReuseV1' if decode_only else 'PPCRefModVisualReuseV2'
    return {**graph, k: {**original, 'class_type': kind}}



NODE_CLASS_MAPPINGS = {'PPCScopedDeferredVideoV1': PPCScopedDeferredVideoV1}


def _cache_continuous_images(graph, key):
    # Wrap this reference consumer only. Leave the sampler and decoder independent.
    if not key.endswith(".9482140"):
        return graph
    prefix = key[:-len("9482140")]
    test, wrap = prefix+"939270001", prefix+"939270002"
    node = graph[key]
    src = node["inputs"]
    if (node["class_type"] != "PPCRefModPersonReuseV1" or test in graph or wrap in graph
            or src.get("vae") != ["227",0] or src.get("window_count") != [prefix+"409604",0]
            or src.get("use_character") != ["9482000",0] or src.get("use_product") != ["9482090",0]
            or prefix+"409604" not in graph):
        return graph
    return {**graph,
            test: {"class_type":"ComfyMathExpression", "inputs":{
                "expression":"a > 1", "values.a":src["window_count"]}},
            wrap: {"class_type":"PPCOrderImageReferenceVAEV1",
                   "inputs":{"vae":src["vae"], "enabled":[test,2]}},
            key: {**node,"inputs":{**src,"vae":[wrap,0]}}}
