"""Resolve an ordered chain of single-consumer conditional choices."""
class _Any(str):
    def __ne__(self, other):
        return False

_any = _Any("*")


class PPCOrderedChoice:
    CATEGORY = "PPC/Logic"
    FUNCTION = "select"
    RETURN_TYPES = (_any,)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pattern": ("STRING", {"default": "11"}),
                "flag1": ("BOOLEAN", {"forceInput": True}),
                "pick1": (_any, {"lazy": True}),
                "fallback": (_any, {"lazy": True}),
            },
            "optional": {
                key + str(index): (kind, {"lazy": True, "forceInput": True})
                for index in range(2, 10)
                for key, kind in (("flag", "BOOLEAN"), ("pick", _any))
            },
        }

    @staticmethod
    def _next(pattern, args):
        if not isinstance(pattern, str) or not 2 <= len(pattern) <= 9 or set(pattern) - set("01"):
            raise ValueError("Invalid choice pattern")
        for i, bit in enumerate(pattern, 1):
            key = "flag" + str(i)
            flag = args.get(key)
            if flag is None:
                return key
            if bool(flag) == (bit == "1"):
                return "pick" + str(i)
        return "fallback"

    def check_lazy_status(self, pattern, **kwargs):
        key = self._next(pattern, kwargs)
        return [key] if kwargs.get(key) is None else []

    def select(self, pattern, **kwargs):
        key = self._next(pattern, kwargs)
        if key.startswith("flag") or key not in kwargs:
            raise ValueError("Incomplete choice")
        return (kwargs[key],)


NODE_CLASS_MAPPINGS = {"PPCOrderedChoice": PPCOrderedChoice}
