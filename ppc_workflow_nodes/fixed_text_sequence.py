"""Execute a fixed chain of text operations with a common JSON context."""
from .fixed_text_nodes import FIXED_TEXT_CLASS_MAPPINGS


_GROUPS = {'799251': ('7801131', '7801561', '7801562', '7801563', '7801564', '7801565', '7801566', '7801133', '7801132', '500116', '799251'),
 '500100': ('7801121',
            '7801551',
            '7801552',
            '7801553',
            '7801554',
            '7801555',
            '7801556',
            '7801123',
            '7801122',
            '500100'),
 '765200': ('7801102',
            '7801591',
            '7801592',
            '7801103',
            '7801531',
            '7801532',
            '7801104',
            '7801105',
            '7801541',
            '7801542',
            '7801543',
            '7801544',
            '7801545',
            '7801546',
            '7801113',
            '7801106',
            '760014',
            '760015',
            '762020',
            '760019',
            '765200'),
 '7801101': ('760018', '760021', '760013', '7801521', '7801522', '7801101'),
 '7801108': ('7801581', '7801107', '7801108'),
 '7801111': ('7801601', '7801631', '7801111'),
 '7801683': ('7801643', '7801645', '7801683'),
 '7801684': ('7801651', '7801661', '7801671', '7801684'),
 '7801685': ('762009', '7801685')}


# Each operation below was followed by a blocking error check. This
# differs from the original groups, which forward even packed errors.
_CHECKED_STEPS = ("799253", "978001", "978005", "978003", "979001", "979003")


def _checked(input_text, input_json):
    for key in _CHECKED_STEPS:
        operation = FIXED_TEXT_CLASS_MAPPINGS["PPCFixed" + key]()
        if key == "978005":
            result = operation.run(input_text=input_text)
        else:
            result = operation.run(input_text=input_text, input_json=input_json)
        if (not isinstance(result, tuple) or len(result) != 3
                or type(result[2]) is not bool):
            raise ValueError("Invalid fixed step result")
        if result[2]:
            return result
        input_text = result[0]
    return result


class PPCFixedTextSequence:
    CATEGORY = "PPC/Fixed workflow operations"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "group": (list(_GROUPS) + [_CHECKED_STEPS[-1]],),
            "input_text": ("STRING", {"forceInput": True}),
            "input_json": ("STRING", {"forceInput": True}),
        }}

    def run(self, group, input_text, input_json):
        if type(group) is str and group == _CHECKED_STEPS[-1]:
            return _checked(input_text, input_json)
        if type(group) is not str or group not in _GROUPS:
            raise ValueError("Unknown fixed text group")
        # The original edges forward output zero even for a packed error.
        for key in _GROUPS[group]:
            op = FIXED_TEXT_CLASS_MAPPINGS["PPCFixed" + key]()
            if group == "799251" and key != group:
                result = op.run(input_text=input_text)
            else:
                result = op.run(input_text=input_text, input_json=input_json)
            input_text = result[0]
        return result
