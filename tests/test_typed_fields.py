import json
import unittest

from yunlu_nodes.typed_fields import PPCTypedFields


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
