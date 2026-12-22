"""Typed window calculations. No changes to frames or audio samples."""
import math


def _finite(*values):
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in values):
        raise ValueError("Expected finite times")


def _frames(*values):
    if any(type(x) is not int for x in values):
        raise ValueError("Expected integer frame counts")


class _Clock:
    CATEGORY = "PPC/Timing"
    FUNCTION = "measure"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {name: (kind, {"forceInput": True})
                             for name, kind in cls.ports}}


class PPCWindowHoldBounds(_Clock):
    ports = (("requested", "FLOAT"), ("measured", "FLOAT"), ("keep", "INT"),
             ("offset", "INT"), ("available", "INT"))
    RETURN_TYPES = ("BOOLEAN", "INT")
    RETURN_NAMES = ("can_trim", "frames")

    def measure(self, requested, measured, keep, offset, available):
        _finite(requested, measured)
        _frames(keep, offset, available)
        frames = math.floor(requested * 24 + 0.5)
        return (abs(requested - measured) < 0.0001 and 1 <= frames < keep
                and frames <= available - offset, frames)


class PPCWindowCropBounds(_Clock):
    ports = (("render", "INT"), ("start", "INT"), ("delivered", "INT"))
    RETURN_TYPES = ("BOOLEAN", "FLOAT", "INT", "FLOAT")
    RETURN_NAMES = ("extend", "start_seconds", "frames", "seconds")

    def measure(self, render, start, delivered):
        _frames(render, start, delivered)
        count = render - start
        return count > delivered, start / 24, count, count / 24


class PPCWindowBedBounds(_Clock):
    ports = (("start", "FLOAT"), ("stop", "FLOAT"), ("neighbor", "FLOAT"),
             ("duration", "FLOAT"))
    RETURN_TYPES = ("BOOLEAN", "FLOAT", "FLOAT", "FLOAT", "FLOAT")
    RETURN_NAMES = ("eligible", "span", "left_start", "remaining", "right_start")

    def measure(self, start, stop, neighbor, duration):
        _finite(start, stop, neighbor, duration)
        span = stop - start
        eligible = (start >= 0.42399 and 0.064 <= span <= 4
                    and neighbor - stop >= 0.42399 and duration + 0.000016 >= neighbor)
        return eligible, float(span), start - 0.056, float(duration - stop), stop + 0.032


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (
    PPCWindowHoldBounds, PPCWindowCropBounds, PPCWindowBedBounds,
)}
