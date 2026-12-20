"""Expand a digest-pinned video fallback only when the merged path is inactive."""
import hashlib, json
PIN = '6274ce93827a169ed79051489ea8099b935271f424d583b7d3c5c735a6bb3056'

class PPCFixedLazyVideo8:
    _plan_digest = PIN
    CATEGORY = 'PPC/Video'
    FUNCTION = 'expand'
    RETURN_TYPES = ('VIDEO',)

    @classmethod
    def INPUT_TYPES(cls):
        return {'optional': {'protect_shot_scene': ('BOOLEAN', {'default': False})}, 'required': {'merged': ('BOOLEAN',), 'plan': ('STRING', {'multiline': True}), **{'flag%d' % i: ('BOOLEAN',) for i in range(7)}}}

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
