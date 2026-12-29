"""Private candidate. Defer fixed branches; inputs represent links, never user-provided serialized code."""
import hashlib
import json

class _PinnedBranch:
    CATEGORY = 'PPC/Flow'
    FUNCTION = 'expand'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'plan': ('STRING', {'multiline': True})},
                'optional': {'source%d' % j: ('*', {'rawLink': True, 'lazy': True, 'forceInput': True})
                             for j in range(cls._width)},
                'hidden': {'unique_id':'UNIQUE_ID','dynprompt':'DYNPROMPT'}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')

    def check_lazy_status(self, **kwargs):
        return []

    def expand(self, plan, unique_id, dynprompt, **raw):
        if type(plan) is not str or len(plan)>120000 or hashlib.sha256(plan.encode()).hexdigest() not in self._pins:
            raise ValueError("UNVERIFIED_BRANCH")
        spec = json.loads(plan)
        expected = {'source%d' % j: link for j,link in enumerate(spec['ports'])}
        if (unique_id != spec['root'] or set(raw)!=set(expected) or
                any(type(raw[k]) is not list or len(raw[k])!=2 or type(raw[k][1]) is not int or raw[k]!=v
                    or not dynprompt.has_node(v[0]) for k,v in expected.items())):
            raise ValueError("BRANCH_BOUNDARY_MISMATCH")
        from comfy_execution.graph_utils import GraphBuilder
        graph = GraphBuilder()
        children = {k: graph.node(n['class_type'],id=k) for k,n in spec['nodes'].items()}
        for k,n in spec['nodes'].items():
            for slot,value in n['inputs'].items():
                if type(value) is list and value[0] in children:
                    value=children[value[0]].out(value[1])
                children[k].set_input(slot, value)
        return {'expand':graph.finalize(), 'result':(children[spec['root']].out(0),)}

class PPCDeferredSlotImageV1(_PinnedBranch):
    RETURN_TYPES=('IMAGE',)
    _width=7
    _pins=frozenset(('68b7aec6cbca6c52563afa33445cc0072dc01dc2f8f37fcc4eb6b1a7da8e3330', '19f13f523b2c1c901522c28e5cb215fdb93b6ac3ea7e97115b5158f4d8d5e750', 'd421cda645d2687ad06104deedf9e86a3ebc7b467b90caf2e095a3a1aefd5e1b', '40f47e97d4ec80b6b73d8dbb82ddfe79aaa2c9d8fd909e02c944106b83e68952', '15a23e0b724c020e89adf80b84c066747bceae5fa0d4bb33fd00f4da6f1dd960', '3b83425eb869289dc86ffeefc446899d79796c26e276ee60a2d83a31a30c22f9', '175be60ca960034b42fa8cb79c684b7719b307874c1177cecbed96c058e95846', '658eddbc5932d741d152b2a3b74cfcd4f09d0aa0361a92de965dea0fe0a0533f', '5f287059ee7011fef473cf96abc2ce2d91e50fc66997d0d2a20a41c77e6dbc69'))

class PPCDeferredShotLoopV1(_PinnedBranch):
    RETURN_TYPES=('VIDEO',)
    _width=86
    _pins = frozenset((
        '6bc5db03f2a6c8b3b73c8a085c60931d9491a75bd5795285d7b5b449d015d291',
        'fa6663792191e7b9d0aa5f7c431e8b75e7b070443b0832d1b2346e9c23383e7a',
        'bd58b31bc166087b39e1a711bc002de23738a3b9ffdbf0636a0b83e0752440b1',
    ))

NODE_CLASS_MAPPINGS={c.__name__:c for c in (PPCDeferredSlotImageV1,PPCDeferredShotLoopV1)}
