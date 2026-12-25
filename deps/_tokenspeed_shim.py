# Lazy shim: tokenspeed_triton.* -> vanilla triton.* (see tokenspeed_shim.pth).
# Avoids the vendor tokenspeed-triton dual-module resolution failure inside the
# sglang server process. Registered via .pth at interpreter startup, before any
# tokenspeed_kernel_amd import. Verified 2026-12-25 (quantize_a8 + moe_shared_decode).
import sys
import importlib
import importlib.abc
import importlib.machinery

_SHIM_MAP = {
    "tokenspeed_triton": "triton",
    "tokenspeed_triton.language": "triton.language",
    "tokenspeed_triton.language.core": "triton.language.core",
    "tokenspeed_triton.experimental": "triton.experimental",
    "tokenspeed_triton.experimental.gluon": "triton.experimental.gluon",
    "tokenspeed_triton.experimental.gluon.language": "triton.experimental.gluon.language",
    "tokenspeed_triton.experimental.gluon.language._core": "triton.experimental.gluon.language._core",
}


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, vanilla_name):
        self.vanilla_name = vanilla_name

    def create_module(self, spec):
        return importlib.import_module(self.vanilla_name)

    def exec_module(self, module):
        pass


class _TsShimFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        vanilla = _SHIM_MAP.get(fullname)
        if vanilla is None:
            return None
        return importlib.machinery.ModuleSpec(fullname, _AliasLoader(vanilla))


if not any(isinstance(f, _TsShimFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _TsShimFinder())
