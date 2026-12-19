import json
import unittest

from yunlu_nodes.typed_fields import (PPCTypedFields, PPCWindowFrameFields,
                                      PPCWindowContextFields, PPCWindowDeliveryFields, PPCWindowAudioFields, PPCWindowSelectionFields)


class TypedFieldsTest(unittest.TestCase):
    def setUp(self):
        self.keys = [f"k{i}" for i in range(35)]
        self.values = ["line\n2"] + list(range(-7, 7)) + [True, False] * 10
        self.obj = dict(zip(self.keys, self.values))
        self.names = json.dumps(self.keys)

    def test_order_and_types(self):
        node = PPCTypedFields()
        obj = dict(reversed(list(self.obj.items())))
        obj["extra"] = 0
        output = node.read(json.dumps(obj), self.names)
        self.assertEqual(output, tuple(self.values))
        self.assertEqual(tuple(map(type, output)), tuple(map(type, self.values)))
        self.assertEqual(len(set(node.RETURN_NAMES)), len(output))
        self.assertEqual(len(node.RETURN_TYPES), len(output))

    def test_missing_and_wrong_type(self):
        for key, old in self.obj.items():
            obj = self.obj.copy()
            del obj[key]
            with self.assertRaises(ValueError):
                PPCTypedFields().read(json.dumps(obj), self.names)
            for value in (True, 1, None, {}, [], "0", 1.0):
                if type(value) is not type(old):
                    obj[key] = value
                    with self.assertRaises(ValueError):
                        PPCTypedFields().read(json.dumps(obj), self.names)

    def test_bad_schema(self):
        for keys in (None, {}, self.keys[:-1], self.keys + ["end"],
                     *([bad] + self.keys[1:] for bad in ("", "k1", 1, {}, []))):
            with self.assertRaises(ValueError):
                PPCTypedFields().read(json.dumps(self.obj), json.dumps(keys))
        for obj in ("{", "[]", "null"):
            with self.assertRaises(ValueError):
                PPCTypedFields().read(obj, self.names)


class WindowFrameFieldsTest(unittest.TestCase):
    def setUp(self):
        self.reader = PPCWindowFrameFields()
        self.plan = dict(enabled=False, crop_enabled=True, delivered_frames=73,
                         render_frames=107, crop_start_frames=24,
                         head_trim=dict(enabled=True, render_frames=90, delivered_frames=56))

    def test_ports_preserve_distinct_frame_counts(self):
        values = self.reader.read(json.dumps(self.plan))
        self.assertEqual(values, (False, True, 73, 107, 24, True, 90, 56))
        self.assertEqual(self.reader.RETURN_TYPES,
                         ("BOOLEAN", "BOOLEAN", "INT", "INT", "INT", "BOOLEAN", "INT", "INT"))
        self.assertEqual(len(set(self.reader.RETURN_NAMES)), 8)

    def test_input_order_and_unrelated_keys(self):
        self.plan["source"] = "unused"
        reverse = dict(reversed(list(self.plan.items())))
        self.assertEqual(self.reader.read(json.dumps(reverse)), self.reader.read(json.dumps(self.plan)))

    def test_missing_or_invalid_fields(self):
        for obj in (self.plan, self.plan["head_trim"]):
            for key, value in list(obj.items()):
                del obj[key]
                with self.assertRaises(ValueError):
                    self.reader.read(json.dumps(self.plan))
                for invalid in (None, "1", 1.0, 1 if type(value) is bool else True):
                    obj[key] = invalid
                    with self.assertRaises(ValueError):
                        self.reader.read(json.dumps(self.plan))
                obj[key] = value

    def test_invalid_document(self):
        for raw in ("[]", "null", "{", "0", "{}"):
            with self.assertRaises(ValueError):
                self.reader.read(raw)


class WindowScalarTest(unittest.TestCase):
    examples = (
        (PPCWindowSelectionFields, {"carry_image": True, "first_frame_enabled": False, "model_frames": 81,
                                    "keep_count": 74, "keep_start": 7}),
        (PPCWindowContextFields, {"enabled": False, "crop_enabled": True, "context_seconds": 0, "donor_start": 0.5}),
        (PPCWindowDeliveryFields, {"delivered_frames": 73, "crop_start_frames": 3, "delivered_seconds": 73 / 24,
                                   "crop_start_seconds": 3 / 24}),
        (PPCWindowAudioFields, {"target_samples": 97333, "pad_samples": 0, "trim_seconds": 3.04166,
                                "fade_in_seconds": 0.002}),
    )

    def test_values_and_types(self):
        for cls, row in self.examples:
            raw = json.dumps(dict(reversed(list(row.items()))))
            values = cls().read(raw)
            self.assertEqual(values, tuple(row.values()))
            self.assertEqual(tuple(row), cls.RETURN_NAMES)
            self.assertEqual(tuple(type(x) for x in values), tuple(
                {"BOOLEAN": bool, "INT": int, "FLOAT": float}[kind] for kind in cls.RETURN_TYPES))

    def test_missing_wrong_types_and_nonfinite(self):
        for cls, row in self.examples:
            for field, kind in zip(cls.RETURN_NAMES, cls.RETURN_TYPES):
                bad = {"BOOLEAN": [0, 1], "INT": [False, 1.0], "FLOAT": [True, float("nan"), float("inf"), 10**400]}
                for value in [None, "0", {}, *bad[kind]]:
                    with self.assertRaises(ValueError):
                        cls().read(json.dumps({**row, field: value}))
                with self.assertRaises(ValueError):
                    cls().read(json.dumps({k: v for k, v in row.items() if k != field}))
            for raw in ("null", "[]", "{"):
                with self.assertRaises(ValueError):
                    cls().read(raw)

    def test_selection_does_not_reinterpret_speech_metadata(self):
        row = dict(carry_image=False, first_frame_enabled=True, model_frames=49, keep_count=48, keep_start=1)
        for extra in ({}, {"final_spoken_segment": True}, {"final_spoken_segment": False}):
            self.assertEqual(PPCWindowSelectionFields().read(json.dumps({**row, **extra})), (False, True, 49, 48, 1))
