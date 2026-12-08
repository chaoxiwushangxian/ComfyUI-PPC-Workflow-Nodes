"""Read authored shot grouping independently of reference routing."""


def has_grouped_shots(meta):
    indices = meta.get("authored_shot_indices")
    return isinstance(indices, list) and len(indices) > 1
