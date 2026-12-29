"""Load Fast-FoundationStereo (external/, not edited) and run it on a rectified pair.

Its package names (core, Utils) clash with FoundationStereo's, so use it in its own process.
The checkpoint is a pickled model. It is loaded with weights_only=True and an allowlist
limited to the model's own layer classes and plain containers, not the repo's full unpickling.
"""
import collections
import importlib
import sys
import typing
from pathlib import Path

import numpy as np
import torch

ALLOWED_PREFIXES = ("core.", "torch.nn.modules.", "timm.", "omegaconf.")
ALLOWED_PLAIN = {"builtins.list": list, "builtins.int": int, "builtins.dict": dict, "typing.Any": typing.Any,
                 "collections.defaultdict": collections.defaultdict, "numpy.dtype": np.dtype}


def load(repo, checkpoint, iters=8, max_disp=192):
    sys.path.insert(0, str(Path(repo).resolve()))
    importlib.import_module("core.foundation_stereo")      # also registers the module aliases
    checkpoint = Path(checkpoint).expanduser()
    allowed = [type(np.dtype("f8")), type(np.dtype("f4")), type(np.dtype("i8"))]
    for name in torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint):
        module, attr = name.rsplit(".", 1)
        if name in ALLOWED_PLAIN:
            allowed.append(ALLOWED_PLAIN[name])
        elif name == "numpy.core.multiarray.scalar":
            allowed.append((np._core.multiarray.scalar, name))
        elif name.startswith(ALLOWED_PREFIXES):
            obj = getattr(importlib.import_module(module), attr)
            if not isinstance(obj, type):
                raise RuntimeError(f"checkpoint asks for a non-class: {name}")
            allowed.append(obj)
        else:
            raise RuntimeError(f"checkpoint asks for an unexpected global: {name}")
    with torch.serialization.safe_globals(allowed):
        model = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.args.valid_iters, model.args.max_disp = iters, max_disp
    return model.cuda().eval()


@torch.no_grad()
def disparity(model, left, right, scale=1.0):
    """Disparity at the inference size (scale it back up to full-resolution pixels yourself)."""
    import cv2
    from core.utils.utils import InputPadder
    from Utils import AMP_DTYPE
    if scale != 1:
        left, right = (cv2.resize(i, None, fx=scale, fy=scale) for i in (left, right))
    h, w = left.shape[:2]
    a, b = (torch.as_tensor(i).cuda().float()[None].permute(0, 3, 1, 2) for i in (left, right))
    pad = InputPadder(a.shape, divis_by=32, force_square=False)
    a, b = pad.pad(a, b)
    with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
        d = model.forward(a, b, iters=model.args.valid_iters, test_mode=True, optimize_build_volume="pytorch1")
    return pad.unpad(d.float()).cpu().numpy().reshape(h, w)
