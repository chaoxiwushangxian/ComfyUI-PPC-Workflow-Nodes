"""Expand only approved single-pass video and portrait processing plans when requested."""
import hashlib
import json


class _Closed:
    CATEGORY='PPC/Flow'
    FUNCTION='expand'
    @classmethod
    def INPUT_TYPES(cls):
        return dict(required={'plan':('STRING',{'multiline':True,'dynamicPrompts':False})},
            optional={'source%d'%i:('*',{'lazy':True,'rawLink':True,'forceInput':True})for i in range(cls._width)},
            hidden={'unique_id':'UNIQUE_ID','dynprompt':'DYNPROMPT'})
    @classmethod
    def IS_CHANGED(cls,**kwargs):
        return float('nan')
    def check_lazy_status(self,**kwargs):
        return []
    def expand(self,plan,dynprompt,unique_id,**raw):
        if type(plan) is not str or len(plan)>32000 or hashlib.sha256(plan.encode('utf8')).hexdigest()!=self._pin:
            raise ValueError('UNVERIFIED_PLAN')
        spec=json.loads(plan)
        root=spec['root']
        if type(unique_id)is not str or not dynprompt.has_node(unique_id) or dynprompt.get_display_node_id(unique_id)!=root:
            raise ValueError('INVALID_ROOT')
        if not (unique_id==root or self._inside and unique_id.endswith('.'+root)):
            raise ValueError('UNSUPPORTED_CONTEXT')
        prefix=unique_id[:-len(root)]
        if len(raw)!=self._width or dynprompt.get_node(unique_id)['inputs']!={'plan':plan,**raw}:
            raise ValueError('MISSING_INPUTS')
        mapped={}
        for j,(source,port) in enumerate(spec['ports']):
            value=raw.get('source%d'%j)
            expected=prefix+source if source in self._dynamic else source
            if (type(value)is not list or len(value)!=2 or type(value[1])is not int or
                 value!=[expected,port] or not dynprompt.has_node(expected) or
                 dynprompt.get_display_node_id(expected)!=source):
                raise ValueError('INVALID_REFERENCE')
            mapped[source,port]=value
        from comfy_execution.graph_utils import GraphBuilder
        graph=GraphBuilder()
        children={k:graph.node(n['class_type'],id=k)for k,n in spec['nodes'].items()}
        for k,n in spec['nodes'].items():
            for field,v in n['inputs'].items():
                if type(v)is list:
                    v=children[v[0]].out(v[1]) if v[0]in children else mapped[tuple(v)]
                children[k].set_input(field,v)
        return {'expand':graph.finalize(),'result':(children[root].out(0),)}
class PPCDeferredPortraitFinishV1(_Closed):
    RETURN_TYPES=('IMAGE',)
    _width=5
    _inside=True
    _dynamic=('939268064','939720042')
    _pin='302c0d3dfb45f3b48f574732689b1d88061a915278920b151a5c8454ccb9dd84'
    DESCRIPTION = "Deferred expansion v1.1. Supported plan (SHA256): " + _pin

class PPCDeferredSinglePassV1(_Closed):
    RETURN_TYPES=('VIDEO',)
    _width=52
    _inside=False
    _dynamic=()
    _pin='8251183a71c31d3f489d3d799495d8b181b75bb1fa38a184dc6db8dcafc751f7'
    DESCRIPTION = "Deferred expansion v1.1. Supported plan (SHA256): " + _pin

NODE_CLASS_MAPPINGS={n.__name__:n for n in (PPCDeferredSinglePassV1,PPCDeferredPortraitFinishV1)}
