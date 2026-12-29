"""Local equality checks for dense PyTorch tensors, NumPy arrays and nested state.
Import digest(value) in a diagnostic run. No pickle loading or file I/O.
"""

import hashlib
import struct


def digest(value):
    h = hashlib.sha256()

    def field(data):
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)

    def visit(obj):
        if obj is None:
            field(b"null")
        elif type(obj) is bool:
            field(b"true" if obj else b"false")
        elif type(obj) is int:
            field(b"integer")
            field(str(obj).encode())
        elif type(obj) is float:
            field(b"double")
            field(struct.pack(">d", obj))
        elif type(obj) in (str, bytes):
            field(type(obj).__name__.encode())
            field(obj.encode() if type(obj) is str else obj)
        elif isinstance(obj, dict):
            field(b"dict")
            if any(type(k) not in (int, str) for k in obj):
                raise TypeError("use integer or string keys")
            visit(len(obj))
            for key in sorted(obj, key=lambda k: (type(k).__name__, k)):
                visit(key)
                visit(obj[key])
        elif isinstance(obj, (list, tuple)):
            field(b"list" if isinstance(obj, list) else b"tuple")
            visit(len(obj))
            for item in obj:
                visit(item)
        elif type(obj).__module__.split(".")[0] == "torch":
            import torch

            if (
                not isinstance(obj, torch.Tensor)
                or obj.layout != torch.strided
                or obj.is_quantized
                or obj.is_meta
                or obj.is_nested
            ):
                raise TypeError("materialize a dense logical tensor first")
            field(b"torch")
            visit(str(obj.dtype))
            visit(tuple(obj.shape))
            tensor = obj.detach().resolve_conj().resolve_neg().contiguous().reshape(-1)
            field(tensor.view(torch.uint8).cpu().numpy().tobytes())
        elif type(obj).__module__.split(".")[0] == "numpy":
            import numpy as np

            if (
                not isinstance(obj, (np.ndarray, np.generic))
                or obj.dtype.hasobject
                or obj.dtype.fields is not None
                or np.ma.isMaskedArray(obj)
            ):
                raise TypeError("use a plain non-object numeric array")
            field(b"numpy")
            visit(obj.dtype.str)
            visit(tuple(obj.shape))
            field(obj.tobytes(order="C"))
        else:
            raise TypeError(
                f"unsupported type {type(obj)}; provide explicit state fields"
            )

    visit(value)
    return h.hexdigest()
