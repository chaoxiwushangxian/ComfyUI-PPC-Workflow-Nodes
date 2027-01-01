"""Synthetic CPU checks for the opt-in internal reference route. No generation or model downloads."""
import unittest
from copy import deepcopy
from yunlu_nodes import scoped_deferred_video as route
from ppc_workflow_nodes import refmod_consumer as ref
try:
    import torch
except ImportError:
    torch = None


class ReferenceRoute(unittest.TestCase):
    def setUp(self):
        self.prefix = "test.0.0."
        self.key = self.prefix + "9482140"
        self.graph = {
            self.key: dict(class_type="PPCRefModPersonReuseV1",
                inputs=dict(vae=["227", 0], window_count=[self.prefix+"409604", 0],
                            use_character=["9482000", 0], use_product=["9482090", 0])),
            self.prefix+"409604": dict(class_type="SyntheticCount", inputs={}),
            "other": dict(class_type="SyntheticConsumer", inputs=dict(vae=["227", 0]))}

    def test_default_off(self):
        opt = route.PPCScopedDeferredVideoV1.INPUT_TYPES()["optional"]
        for field in ("reuse_person_on_continuous", "reuse_continuous_pictures",
                      "separate_spoken_text", "respect_fixed_location"):
            self.assertEqual(opt[field], ("BOOLEAN", {"default": False}))
        for cls in (ref.PPCRefModPersonReuseV1, ref.PPCRefModDualReuseV1, ref.PPCRefModShotScopeV1):
            for field in ("separate_spoken_text", "respect_fixed_location"):
                self.assertEqual(cls.INPUT_TYPES()["optional"][field], ("BOOLEAN", {"default": False}))

    def test_cache_is_local(self):
        saved = deepcopy(self.graph)
        changed = route._cache_continuous_images(self.graph, self.key)
        self.assertEqual(self.graph, saved)
        self.assertEqual(changed["other"], saved["other"])
        wrapper = changed[changed[self.key]["inputs"]["vae"][0]]
        self.assertEqual(wrapper["class_type"], "PPCOrderImageReferenceVAEV1")
        self.assertEqual(wrapper["inputs"]["vae"], ["227", 0])
        branch, output = wrapper["inputs"]["enabled"]
        self.assertEqual(output, 2)
        self.assertEqual(changed[branch]["inputs"]["expression"], "a > 1")
        self.assertEqual(changed[branch]["inputs"]["values.a"], saved[self.key]["inputs"]["window_count"])
        self.assertIs(route._cache_continuous_images(changed, self.key), changed)

    def test_unrecognized_inputs_pass_through(self):
        for name in ("vae", "window_count", "use_character", "use_product"):
            draft = deepcopy(self.graph)
            draft[self.key]["inputs"][name] = ["different", 0]
            self.assertIs(route._cache_continuous_images(draft, self.key), draft)
        for name in ("939270001","939270002"):
            draft = deepcopy(self.graph)
            draft[self.prefix+name] = {}
            self.assertIs(route._cache_continuous_images(draft, self.key), draft)
        for name in ("PPCRefModMultiWindow", "PPCRefModDualReuseV1", "PPCRefModVisualReuseV2"):
            draft = deepcopy(self.graph)
            draft[self.key]["class_type"] = name
            self.assertIs(route._cache_continuous_images(draft, self.key), draft)

    @unittest.skipIf(torch is None, "torch unavailable")
    def test_image_and_person_reuse(self):
        from yunlu_nodes.reference_tools_reference_vae import PPCOrderImageReferenceVAEV1
        class Base:
            vae_dtype = torch.float32
            output_device = "cpu"
            def __init__(self):
                self.calls = [0, 0]
            def encode(self, pixels):
                self.calls[0] += 1
                return pixels.clone()
            def decode(self, latent):
                self.calls[1] += 1
                return latent.clone()
        raw = Base()
        with torch.inference_mode():
            for job in (1, 2):
                wrapped = ref._WindowVAE(PPCOrderImageReferenceVAEV1().prepare(raw, True)[0])
                person = torch.ones(1,24,2,4,4)
                p = torch.zeros(1,32,32,3)
                q = torch.ones_like(p)
                for _ in range(2):
                    for x in (p,q):
                        y = wrapped.encode(x)
                        self.assertTrue(torch.equal(x,y))
                        y.fill_(0.5)
                    value = wrapped.decode(person)
                    self.assertTrue(torch.equal(person, value))
                    value.zero_()
                q[:,3,4,0] = 0.
                self.assertTrue(torch.equal(q, wrapped.encode(q)))
                self.assertEqual(raw.calls, [3*job,job])
