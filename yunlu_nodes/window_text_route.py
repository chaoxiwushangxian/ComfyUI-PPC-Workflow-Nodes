"""Route a fixed text profile, requesting only values used by the selected path."""
import hashlib
import json
import re

from .regex_sequence import PPCRegexSequence
from ppc_workflow_nodes.fixed_text_nodes import FIXED_TEXT_CLASS_MAPPINGS


def rx(params):
    flags = 0
    for name, bit in [('case_insensitive',re.I),('multiline',re.M),('dotall',re.S)]:
        if params[name]:
            flags |= bit
    return re.compile(params['regex_pattern'], flags)

class WindowText:
    def __init__(self, group, sequence):
        self.rx = {}
        self.rules = {}
        self.sequence = sequence
        for k,n in group.items():
            p = n['inputs']
            if n['class_type'] in ('RegexExtract','RegexReplace'):
                self.rx[k] = rx(p), p
            if n['class_type']=='PPCRegexSequence':
                self.rules[k] = p['rules']
        for keys in [('982083016','982083017'), ('985124000','985124001','985124002'), ('985124100','985124101','985124102')]:
            if any(self.rx[k][1]['mode']!='First Group' or self.rx[k][1]['group_index']!=i+1 or
                   self.rx[k][0]!=self.rx[keys[0]][0] for i,k in enumerate(keys)):
                raise ValueError('unexpected extraction mode')
    def sub(self, k, s):
        pattern, opt = self.rx[k]
        return pattern.sub(opt['replace'],s,count=opt['count'])
    def chunks(self,k,s):
        p = self.rx[k][0]
        m = p.search(s)
        return m.groups() if m else ('',)*p.groups
    def seq(self,k,s):
        return self.sequence.apply(string=s, rules=self.rules[k])[0]

    def render(self, take):
        # take accepts (source,port). A row never reads any other row.
        text = take('982083007',0)
        if take('982083019',0) or take('999310101',0):
            left,right = self.chunks('982083016',text)
            text = left + str(take('982083015',0)) + right
        pre,content,post = self.chunks('985124000',self.sub('999310192',text))
        raw = '\x1e'.join([content]+[str(take(k,0)) for k in ('985124004','985124007','985124009')])
        center, = self.chunks('985124016',self.seq('985124015',raw))
        # Keep the second parse, even when the first parse fails.
        head,body,tail = self.chunks('985124100',pre+center+post)
        character,product = take('9482000',0),take('9482090',0)
        v0,v1 = take('910100',1),take('910101',1)
        if character==1 and v0==0:
            body = self.sub('985124106' if product else '985124105',body)
        if product==1 and v1==0:
            body = self.sub('985124109',body)
        body = self.seq('939261003',body)
        if take('939262006',0):
            body = self.seq('939263001',body)
        return head + self.seq('939267004',body) + tail


class FixedText:
    def __init__(self, spec, seq):
        self.rx = {}
        self.rules = {}
        self.fmt = {}
        self.seq_call = seq.apply
        for key,node in spec.items():
            args = node['inputs']
            op = node['class_type']
            if op in ('RegexMatch','RegexReplace'):
                self.rx[key] = rx(args),args
            if op == 'PPCRegexSequence':
                self.rules[key] = args['rules']
            if op == 'StringFormat':
                self.fmt[key] = args['f_string']
    def match(self,key,s):
        return self.rx[key][0].search(s) is not None
    def seq(self,key,s):
        return self.seq_call(string=s,rules=self.rules[key])[0]
    def sub(self,key,s):
        r,params=self.rx[key]
        return r.sub(params['replace'],s,count=params['count'])

class ShotPlan(FixedText):
    def __init__(self,spec,seq,registry):
        super().__init__(spec,seq)
        self.ops=[registry['PPCFixed'+i]().run for i in ('500042','500044','500161','500047','7801603','500049','798201','798202','798203','798204')]
    def render(self,take):
        if self.match('999202001',take('500030',0)) and self.match('999202002',take('500031',0)):
            adjust=self.match('999202003',take('730005',0))
        else:
            adjust=take('97020064',0)
        plan=take('999202012' if adjust else '500031',0)
        context=take('500048',0)
        # All ten forward output zero, including a packed rejection.
        a,b,c,d,e,f,*finish=self.ops
        plan=a(input_text=plan,input_json=take('730005',0),scene_scope_contract=True,visibility_guard=True)[0]
        plan=b(input_text=plan,input_json=context)[0]
        plan=c(input_text=plan)[0]
        plan=d(input_text=plan,input_json=context,scene_scope_contract=True)[0]
        plan=e(input_text=plan,input_json=context)[0]
        plan=f(input_text=plan,input_json=context,scope_numbered_retention=False)[0]
        for stage in finish:
            plan=stage(input_text=plan)[0]
        return plan

class ReferencePlan(FixedText):
    def render(self,take):
        count=take('982083001',0)
        seg=take('939730001' if count>0 else '982083003',0)
        if self.match('887900158',take('9482060',0)):
            s=self.fmt['887900161'].format(a=count,b=seg,c=take('887900160',0))
        else:
            s=self.fmt['982083099'].format(a=count,b=seg)
        if take('939740006',0):
            s=self.sub('939720060',s)
            original=take('939720006',0)
            if not self.match('939730004',original):
                s=self.seq('939740010',s)
            elif not self.match('943800011',self.seq('943800010',original)):
                s=self.seq('943800012',s)
            if take('939720012',0):
                s=self.seq('939265004',s)
        if not take('941360009',0):
            return s
        s=self.sub('941340001',s)
        if not take('941360010',0):
            return s
        if not take('944520002',0):
            return self.sub('941360040',s)
        return self.sub('944553001',self.seq('944520003',s))

PROFILES={
'ca438c0a4e4e5f3a0abc1597a0794a4ad22642966e420e564714007587c068f5':('985124111',WindowText),
'f8014ac8982894fc220675c9b886594fb61e0ce4076496d8531f108856ea3cda':('798204',ShotPlan),
'5728fd8f7ffb7f6434bdb3fd79e577d0b0d7e70ff9e11e6a75ae3c53d7734802':('941360012',ReferencePlan)}
def readprofile(config):
    if type(config)!=str or not 0<len(config)<65536:
        raise ValueError('INVALID_CONFIGURATION')
    pair=PROFILES.get(hashlib.sha256(config.encode()).hexdigest())
    if not pair:raise ValueError('UNKNOWN_CONFIGURATION')
    root,cls=pair
    spec=json.loads(config)
    ext=sorted(set(tuple(v) for n in spec.values() for v in n['inputs'].values()
            if type(v)==list and v[0] not in spec))
    ports={v:'v'+str(i) for i,v in enumerate(ext)}
    fixed=cls(spec,PPCRegexSequence(),FIXED_TEXT_CLASS_MAPPINGS) if cls is ShotPlan else cls(spec,PPCRegexSequence())
    return root,ports,fixed

def request(root,inputs,plan):
    # Only ask for active values, in particular do not pull a scene fallback when count>0.
    if root=='985124111':
        active=['910100','910101','939262006','9482000','9482090',
                '982083007','982083019','985124004','985124007','985124009']
        # Match short-circuit truth testing in WindowText.render.
        # A missing upstream value must not force either fallback path.
        first = inputs.get('982083019')
        if first is not None:
            if not first:
                active.append('999310101')
            if first or inputs.get('999310101'):
                active.append('982083015')
        return active
    if root=='798204':
        active=['500030','500031','730005','500048']
        if all(inputs.get(k) is not None for k in active[:3]):
            if plan.match('999202001',inputs['500030']) and plan.match('999202002',inputs['500031']):
                use=plan.match('999202003',inputs['730005'])
            else:
                active.append('97020064')
                use=inputs.get('97020064')
            if use:active.append('999202012')
        return active
    active=['982083001','9482060','939740006','941360009']
    if inputs.get('982083001') is not None:
        active.append('939730001' if inputs['982083001']>0 else '982083003')
    if inputs.get('9482060') is not None and plan.match('887900158',inputs['9482060']):
        active.append('887900160')
    if inputs.get('939740006'):active.extend(['939720006','939720012'])
    if inputs.get('941360009'):
        active.append('941360010')
        if inputs.get('941360010'):active.append('944520002')
    return active

class PPCWindowTextRouteV1:
    DESCRIPTION = "Lazy text routing v1.1. Supported profiles (SHA256): " + ", ".join(sorted(PROFILES))
    CATEGORY='PPC/Text'
    RETURN_TYPES=('STRING',)
    FUNCTION='apply'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'config':('STRING',{'multiline':True,'dynamicPrompts':False})},
                'optional':{'v'+str(i):('*',{'forceInput':True,'lazy':True}) for i in range(12)}}
    def __init__(self):
        self._fixed=None
    def profile(self,config,kw):
        state=self._fixed
        if state is None or state[0]!=config:
            state=(config,readprofile(config))
            self._fixed=state
        root,wires,plan=state[1]
        if set(kw)!=set(wires.values()):
            raise ValueError('BOUNDARY_MISMATCH')
        return root,wires,plan
    def check_lazy_status(self,config,**kw):
        root,ports,plan=self.profile(config,kw)
        by_id={src:kw[name] for (src,index),name in ports.items()}
        needed=set(request(root,by_id,plan))
        return [name for (src,idx),name in ports.items() if src in needed and kw[name] is None]
    def apply(self,config,**kw):
        root,wires,plan=self.profile(config,kw)
        def get(k,idx):
            value=kw[wires[k,idx]]
            if value is None:raise ValueError('ACTIVE_INPUT_MISSING')
            return value
        return (plan.render(get),)

NODE_CLASS_MAPPINGS={"PPCWindowTextRouteV1":PPCWindowTextRouteV1}
