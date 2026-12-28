"""Strict reader for the two leading HDUs of the planned TESS science files."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.io import fits

from .plan import Frame, digest

BLOCK = 2880
SHAPE = (2078, 2136)
SCIENCE = np.s_[:2048, 44:2092]
OFFSET = 44
RAW_BYTES = SHAPE[0] * SHAPE[1] * 4
DATA_BYTES = (RAW_BYTES + BLOCK - 1) // BLOCK * BLOCK
HEADER_LIMIT = BLOCK * 32
MAX_PREFIX = HEADER_LIMIT + DATA_BYTES
NORMAL = 20160 + DATA_BYTES


def checksum(data):
    """The sum of an intact HDU including CHECKSUM is one's-complement negative zero."""
    if not 0 < len(data) <= MAX_PREFIX or len(data) % BLOCK:
        raise ValueError("invalid FITS block count")
    total = int(np.frombuffer(data, ">u4").sum(dtype=np.uint64))
    while total >> 32:
        total = (total & 0xFFFFFFFF) + (total >> 32)
    return total == 0xFFFFFFFF


def header(data, start):
    for offset in range(start, min(HEADER_LIMIT, len(data) - 79), 80):
        if data[offset : offset + 80] == b"END".ljust(80):
            end = (offset // BLOCK + 1) * BLOCK
            if end > len(data) or data[offset + 80 : end].strip(b" "):
                raise ValueError("wrong FITS header padding")
            text = data[start:end].decode("ascii")
            h = fits.Header.fromstring(text)
            if not h.get("CHECKSUM"):
                raise ValueError("missing HDU checksum")
            return h, end
    raise ValueError("unterminated FITS header")


def layout(data):
    primary, off = header(data, 0)
    if not primary.get("SIMPLE") or primary["NAXIS"] != 0 or not primary["EXTEND"]:
        raise ValueError("unexpected primary HDU")
    image, start = header(data, off)
    required = {
        "XTENSION": "IMAGE",
        "BITPIX": -32,
        "NAXIS": 2,
        "NAXIS1": SHAPE[1],
        "NAXIS2": SHAPE[0],
        "PCOUNT": 0,
        "GCOUNT": 1,
    }
    if any(image.get(k) != v for k, v in required.items()):
        raise ValueError("unsupported FFI geometry")
    if image.get("BZERO", 0) != 0 or image.get("BSCALE", 1) != 1:
        raise ValueError("unexpected scaling")
    return primary, off, image, start


@dataclass(frozen=True)
class Observation:
    frame: Frame
    pixels: np.ndarray
    metadata: fits.Header
    length: int
    sha256: str

    def record(self):
        return {
            "name": self.frame.name,
            "bytes": self.length,
            "sha256": self.sha256,
            "pixel_sha256": digest(self.pixels.astype("<f4", copy=False).tobytes()),
            "quality": int(self.metadata["DQUALITY"]),
            "nonfinite": int(np.count_nonzero(~np.isfinite(self.pixels))),
        }


def parse(data: bytes, frame: Frame) -> Observation:
    primary, off, h, start = layout(data)
    end = start + DATA_BYTES
    if end != len(data):
        raise ValueError("unexpected length of science prefix")
    if not checksum(memoryview(data)[:off]) or not checksum(memoryview(data)[off:end]):
        raise ValueError("HDU checksum failed")
    if (h["CAMERA"], h["CCD"], int(primary["SCCONFIG"])) != (
        frame.camera,
        frame.ccd,
        int(frame.config),
    ):
        raise ValueError("detector or spacecraft configuration mismatch")
    plane = np.frombuffer(data, ">f4", count=SHAPE[0] * SHAPE[1], offset=start).reshape(SHAPE)
    pixels = np.ascontiguousarray(plane[SCIENCE], dtype=np.float32)
    return Observation(frame, pixels, h, end, digest(data))
