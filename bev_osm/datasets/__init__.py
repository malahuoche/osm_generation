"""Raw camera data to native MIA six-layer OSM, with optional geo imports."""

__all__ = ["preprocess"]


def __getattr__(name):
    if name == "preprocess":
        from .preprocess import preprocess
        globals()[name] = preprocess
        return preprocess
    raise AttributeError(name)
