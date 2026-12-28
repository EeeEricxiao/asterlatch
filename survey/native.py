"""C ABI bindings to the same Rust kernels as the plate solver."""

from __future__ import annotations

import ctypes as c
import os
import sys
import threading
import weakref
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROBES = 512
STARS = 1536
COLUMNS = 8 + 9 * 9
SIZE = 3 + (PROBES + STARS) * COLUMNS
DOUBLES = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
FLOATS = np.ctypeslib.ndpointer(np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))


@cache
def library():
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    name = {"darwin": "libasterlatch_core.dylib", "win32": "asterlatch_core.dll"}.get(
        sys.platform, "libasterlatch_core.so"
    )
    path = (target / "release" / name).resolve(strict=True)
    lib = c.CDLL(str(path))
    lib.ast_extract.argtypes = [FLOATS, c.c_size_t, FLOATS, c.c_size_t]
    lib.ast_extract.restype = c.c_int
    lib.ast_classifier.argtypes = lib.ast_extract.argtypes
    lib.ast_classifier.restype = c.c_int
    lib.ast_centroids.argtypes = [FLOATS, c.c_size_t, c.c_size_t, FLOATS, c.c_size_t]
    lib.ast_centroids.restype = c.c_int
    lib.ast_faint.argtypes = lib.ast_centroids.argtypes
    lib.ast_faint.restype = c.c_int
    lib.ast_open.argtypes = [c.c_char_p, c.c_size_t]
    lib.ast_open.restype = c.c_void_p
    lib.ast_close.argtypes = [c.c_void_p]
    lib.ast_close.restype = None
    lib.ast_initial.argtypes = [c.c_void_p, FLOATS, c.c_size_t, DOUBLES, c.c_size_t]
    lib.ast_initial.restype = c.c_int
    lib.ast_solve.argtypes = [c.c_void_p, FLOATS, c.c_size_t, c.c_uint32, DOUBLES, c.c_size_t]
    lib.ast_solve.restype = c.c_int
    lib.ast_sip.argtypes = [DOUBLES, c.c_size_t, c.c_size_t, c.c_uint32, c.c_void_p, c.c_size_t]
    lib.ast_sip.restype = c.c_int
    return lib


@dataclass(frozen=True)
class Pool:
    accepted: int
    bright: np.ndarray
    probes: np.ndarray


def detect(image):
    """Return two matrices with x, y, peak, flux, sky, edge, dx, dy and 81 normalized pixels."""
    if image.shape != (2048, 2048) or image.dtype != np.float32:
        raise ValueError("expected a 2048 × 2048 float32 image")
    image = np.require(image, requirements=["C", "A"])
    out = np.zeros(SIZE, np.float32)
    code = library().ast_extract(image, image.size, out, out.size)
    if code:
        raise ValueError(f"spot detection failed ({code})")
    count, b, p = map(int, out[:3])
    if not 0 <= b <= min(count, STARS) or not 0 <= p <= min(count, PROBES):
        raise ValueError("wrong native matrix lengths")
    rows = out[3:].reshape(-1, COLUMNS)
    return Pool(count, rows[:b].copy(), rows[b : b + p].copy())


def scores(image):
    """Per-probe detector scores. Same input and probe order as detect."""
    if image.shape != (2048, 2048) or image.dtype != np.float32:
        raise ValueError("expected a 2048 × 2048 float32 image")
    image = np.require(image, requirements=["C", "A"])
    out = np.zeros((PROBES, 16), np.float32)
    n = library().ast_classifier(image, image.size, out, out.size)
    if not 0 <= n <= PROBES:
        raise ValueError(f"native detector inference failed ({n})")
    return out[:n]


def centroids(image, sensor):
    """Research-only comparison on a known detector. Never called by the solver."""
    if image.shape != (2048, 2048) or image.dtype != np.float32 or sensor not in range(16):
        raise ValueError("expected a float32 plane and a valid sensor")
    image = np.require(image, requirements=["C", "A"])
    out = np.zeros((STARS, 5), np.float32)
    n = library().ast_centroids(image, image.size, sensor, out, out.size)
    if not 0 <= n <= STARS:
        raise ValueError(f"native subpixel inference failed ({n})")
    return out[:n]


def faint_sources(image, sensor):
    """Native peak selection and faint measurements after detector identification."""
    if image.shape != (2048, 2048) or image.dtype != np.float32 or sensor not in range(16):
        raise ValueError("expected a float32 plane and valid sensor")
    im = np.require(image, requirements=["C", "A"])
    out = np.empty((65536, 11), dtype=np.float32)
    n = library().ast_faint(im, im.size, sensor, out, out.size)
    if not 0 <= n <= len(out):
        raise ValueError(f"native faint readout failed ({n})")
    return out[:n].copy()


METHODS = ("hybrid", "neural", "fixed", "log", "moment", "geometric", "pooled")
FAILURES = ("ok", "few", "identity", "orientation", "support")
SIZE_BOARD = 96 + STARS * 9


@dataclass(frozen=True)
class Report:
    method: str
    status: str
    board: np.ndarray

    @property
    def ok(self):
        return self.status == "ok"

    def require(self):
        if not self.ok:
            raise ValueError(f"no solution ({self.status})")
        return self.board

    @property
    def initial(self):
        return self.require()[32:41].reshape(3, 3)

    @property
    def axes(self):
        return self.require()[41:50].reshape(3, 3)

    @property
    def coeff(self):
        return self.require()[50:92].reshape(21, 2)

    @property
    def ties(self):
        data = self.require()
        return data[96:].reshape(-1, 9)[: int(data[10])]


class Index:
    """Single-owner reusable native catalog. Use as a context manager."""

    def __init__(self, raw):
        if type(raw) is not bytes:
            raise TypeError("expected catalog bytes")
        self._lock = threading.Lock()
        self._handle = library().ast_open(raw, len(raw))
        if not self._handle:
            raise ValueError("invalid voting catalog")
        self._release = weakref.finalize(self, library().ast_close, self._handle)

    def __copy__(self):
        raise TypeError("copying a live sky index is unsupported")

    def __reduce__(self):
        raise TypeError("sky indices are local to this process")

    def close(self):
        with self._lock:
            self._release()

    def __enter__(self):
        if not self._release.alive:
            raise ValueError("index already closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def initial(self, image):
        if image.shape != (2048, 2048) or image.dtype != np.float32:
            raise ValueError("expected an open index and float32 image")
        image = np.require(image, requirements=["C", "A"])
        out = np.zeros(18, np.float64)
        with self._lock:
            if not self._release.alive:
                raise ValueError("index already closed")
            code = library().ast_initial(self._handle, image, image.size, out, out.size)
        if code < 0:
            raise ValueError(f"initial solve error ({code})")
        return code, out

    def solve(self, image, method="hybrid"):
        if image.shape != (2048, 2048) or image.dtype != np.float32:
            raise ValueError("expected float32 image")
        which = METHODS.index(method)
        image = np.require(image, requirements=["C", "A"])
        out = np.zeros(SIZE_BOARD, np.float64)
        with self._lock:
            if not self._release.alive:
                raise ValueError("index already closed")
            code = library().ast_solve(self._handle, image, image.size, which, out, out.size)
        if code < 0 or code >= len(FAILURES):
            raise ValueError(f"native solve error ({code})")
        if code == 0 and (
            not np.isfinite(out).all()
            or out[0] != 1
            or out[1] != which
            or not 0 <= out[2] < 18
            or not 24 <= out[11] <= out[10] <= STARS
        ):
            raise ValueError("broken result layout")
        return Report(method, FAILURES[code], out)


def sip(axes, template, raw=False):
    if axes.shape != (3, 3) or template not in range(18):
        raise ValueError("invalid camera frame or template")
    a = np.require(axes, dtype=np.float64, requirements=["C", "A", "W"])
    text = c.create_string_buffer(8192)
    n = library().ast_sip(a, a.size, template, int(raw), text, c.sizeof(text))
    if not 0 < n < 8192:
        raise ValueError(f"invalid SIP export ({n})")
    return text.raw[:n].decode("ascii")
