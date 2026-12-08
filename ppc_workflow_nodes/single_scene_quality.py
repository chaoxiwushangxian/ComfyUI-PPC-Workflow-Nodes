"""Expose only the three supported video quality settings in a native app."""


class PPCSingleSceneQuality:
    CATEGORY = "PPC/Single Scene"
    FUNCTION = "select"
    RETURN_TYPES = ("FLOAT",)
    LEVELS = {"0.79 MP": .79, "1.2 MP": 1.2, "2.0 MP": 2.0}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"quality": (list(cls.LEVELS), {"default": "1.2 MP"})}}

    def select(self, quality):
        if not isinstance(quality, str) or quality not in self.LEVELS:
            raise ValueError("请选择 0.79、1.2 或 2.0 MP。")
        return (self.LEVELS[quality],)
