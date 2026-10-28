"""Palette transfer modules for emotion-based color manipulation."""


__all__ = [
    "load_model",
    "load_prototypes",
    "run_transfer",
    "run_transfer_multi_preview",
]


def __getattr__(name):
    # Colour matching and its tests do not require a critic/torchvision runtime.
    if name in __all__:
        from . import prototype_palette
        return getattr(prototype_palette, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
