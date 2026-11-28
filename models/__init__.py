from importlib import import_module
from .G2PModel import G2PModel
from .CodexJyutpingModel import CodexJyutpingModel
from .MLXCantoneseJyutpingModel import MLXCantoneseJyutpingModel

__all__ = [
    "G2PModel",
    "ToJyutpingModel",
    "PyCantoneseModel",
    "CantoneseG2PWModel",
    "GoogleTranslateModel",
    "FunAudioModel",
    "CodexJyutpingModel",
    "MLXCantoneseJyutpingModel",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    model = getattr(import_module(f".{name}", __name__), name)
    globals()[name] = model
    return model
