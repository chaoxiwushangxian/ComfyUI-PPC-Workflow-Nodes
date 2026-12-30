"""No real workflow or user data. Test only isolated synthetic paths."""
import hashlib
import json
import sys
import types
import unittest
from unittest.mock import patch
from yunlu_nodes.deferred_finish import PPCDeferredSinglePassV1, PPCDeferredPortraitFinishV1
from yunlu_nodes import window_text_route as text


class StubPrompt:
    def __init__(self, name, vals):
        self.name = name
        self.vals = vals

    def get_display_node_id(self, name):
        return name.rsplit('.', 1)[-1]

    def has_node(self, name):
        return name == self.name or name in ('1','z.1','2')

    def get_node(self, name):
        if name != self.name:
            raise KeyError(name)
        return {'inputs':self.vals}


class Child:
    def __init__(self, name):
        self.name = name
        self.inputs = {}

    def out(self, n):
        return [self.name,n]

    def set_input(self, key, value):
        self.inputs[key] = value


class Builder:
    def __init__(self):
        self.nodes = {}

    def node(self, op, id):
        self.nodes[id] = Child('sub.' + id)
        return self.nodes[id]

    def finalize(self):
        return {key:obj.inputs for key,obj in self.nodes.items()}


class TestDeferredPaths(unittest.TestCase):
    def test_catalog_metadata_and_lazy_ports(self):
        self.assertEqual(len(text.PROFILES), 3)
        for digest in text.PROFILES:
            self.assertIn(digest, text.PPCWindowTextRouteV1.DESCRIPTION)
        for cls, width, result in (
            (PPCDeferredPortraitFinishV1, 5, "IMAGE"),
            (PPCDeferredSinglePassV1, 52, "VIDEO"),
        ):
            self.assertIn(cls._pin, cls.DESCRIPTION)
            self.assertEqual(cls.RETURN_TYPES, (result,))
            ports = cls.INPUT_TYPES()["optional"]
            self.assertEqual(list(ports), ["source%d" % i for i in range(width)])
            for _, settings in ports.values():
                self.assertTrue(settings["rawLink"] and settings["lazy"])
        self.assertNotEqual(PPCDeferredPortraitFinishV1._pin, PPCDeferredSinglePassV1._pin)

    def test_unapproved_branches_refused_before_expansion(self):
        for cls in (PPCDeferredPortraitFinishV1, PPCDeferredSinglePassV1):
            for plan in (None, {}, "{}", "x" * 32001):
                with self.assertRaisesRegex(ValueError, "UNVERIFIED_PLAN"):
                    cls().expand(plan, None, "1")

    def test_types(self):
        for cls,n,out in [(PPCDeferredSinglePassV1,52,'VIDEO'),(PPCDeferredPortraitFinishV1,5,'IMAGE')]:
            info=cls.INPUT_TYPES()
            self.assertEqual(cls.RETURN_TYPES,(out,))
            self.assertEqual(len(info['optional']),n)
            self.assertTrue(all(v[1]['rawLink'] and v[1]['lazy'] for v in info['optional'].values()))
            self.assertEqual(cls().check_lazy_status(),[])
            with self.assertRaisesRegex(ValueError,'UNVERIFIED_PLAN'):
                cls().expand('{}',None,'0')

    def test_scoped_sources(self):
        plan=json.dumps({'root':'5','ports':[['1',0],['2',1]],
                         'nodes':{'4':{'class_type':'Example','inputs':{'x':['1',0]}},
                                  '5':{'class_type':'Example','inputs':{'x':['4',0],'y':['2',1]}}}})
        class Fixture(PPCDeferredPortraitFinishV1):
            _pin=hashlib.sha256(plan.encode()).hexdigest()
            _width=2
            _dynamic=('1',)
        modules={'comfy_execution':types.ModuleType('comfy_execution'),
                 'comfy_execution.graph_utils':types.SimpleNamespace(GraphBuilder=Builder)}
        with patch.dict(sys.modules, modules):
            for prefix in ('','z.'):
                name=prefix+'5'
                args={'plan':plan,'source0':[prefix+'1',0],'source1':['2',1]}
                out=Fixture().expand(**args,unique_id=name,dynprompt=StubPrompt(name,args))
                self.assertEqual(out['result'],(['sub.5',0],))
                self.assertEqual(out['expand']['4']['x'],args['source0'])
                self.assertEqual(out['expand']['5'],{'x':['sub.4',0],'y':['2',1]})
                for wrong in (['2',0],[prefix+'1',True],[prefix+'1',1],['z.1' if not prefix else '1',0]):
                    invalid=dict(args,source0=wrong)
                    with self.assertRaisesRegex(ValueError,'INVALID_REFERENCE'):
                        Fixture().expand(**invalid,unique_id=name,dynprompt=StubPrompt(name,invalid))

    def test_short_circuit_flags(self):
        for first in (None, False, 0, True, 1):
            for second in (None, False, 0, True, 1):
                needed = text.request('985124111',
                    {'982083019':first,'999310101':second},None)
                self.assertEqual('999310101' in needed,
                                 first is not None and not first)
                self.assertEqual('982083015' in needed,
                                 first is not None and bool(first or second))

    def test_text(self):
        reader=text.PPCWindowTextRouteV1()
        self.assertEqual(len(reader.INPUT_TYPES()['optional']),12)
        for value in (None,{},'{}','x'*65537):
            with self.assertRaises(ValueError):
                reader.apply(value)
        plan=types.SimpleNamespace(match=lambda name,value:False)
        self.assertIn('982083003',text.request('941360012',{'982083001':0},plan))
        self.assertNotIn('982083003',text.request('941360012',{'982083001':3},plan))
        self.assertIn('982083015',text.request('985124111',{'982083019':True},plan))
        self.assertNotIn('982083015',text.request('985124111',{'982083019':False,'999310101':False},plan))


if __name__=='__main__':
    unittest.main()
