"""
picture.py - the camera picture of a focus as a small PNG for its card on the chat page (standard library and numpy).

Only for looking: the brightness is scaled so that the focus point is visible. The number on the card is the measured one and
never comes from here.

python -m chatbot.picture    self-test
"""

from __future__ import annotations

import base64
import struct
import zlib

import numpy as np

from config import CHATBOT as SETTINGS


def for_display(values: np.ndarray, row: int, col: int) -> np.ndarray:
    """Camera values (H x W) as gray 0..255 (uint8), linear from the darkest value. White is the brightest value, but at most
    twice the light of the focus point: the point is always at least half bright, also beside a much brighter spot."""
    light = np.asarray(values, dtype=float) - np.min(values)
    white = min(light.max(), 2 * light[row, col]) or light.max() or 1.0
    return np.clip(np.round(255 * light / white), 0, 255).astype(np.uint8)


def png(gray: np.ndarray) -> bytes:
    """An 8-bit gray PNG file of gray (H x W, uint8)."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    height, width = gray.shape
    lines = b"".join(b"\0" + line.tobytes() for line in gray)        # filter type 0 before every line
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(lines, 9)) + chunk(b"IEND", b""))


def for_card(image: dict | None, point: int) -> dict | None:
    """Lab.last_focus_image as {"png" (base64), "width", "height", "row", "col", "divisor"}; None without a picture of this
    point, or if it is too large for a chat."""
    if image is None or image["point"] != point or max(image["values"].shape) > SETTINGS["picture_max_px"]:
        return None
    height, width = image["values"].shape
    data = png(for_display(image["values"], image["row"], image["col"]))
    return {"png": base64.b64encode(data).decode(), "width": width, "height": height,
            **{k: int(image[k]) for k in ("row", "col", "divisor")}}


def read_png(data: bytes) -> np.ndarray:
    """The pixels of a file made by png() (only for the tests)."""
    width, height = struct.unpack(">II", data[16:24])
    size = struct.unpack(">I", data[33:37])[0]
    return np.frombuffer(zlib.decompress(data[41:41 + size]), np.uint8).reshape(height, width + 1)[:, 1:]


if __name__ == "__main__":
    values = np.random.default_rng(0).uniform(2, 40, (6, 9))
    values[1, 7] = 200.0
    gray = for_display(values, 1, 7)
    assert np.array_equal(read_png(png(gray)), gray) and gray[1, 7] == 255 and gray.min() == 0
    values[4, 2] = 20000.0                          # a much brighter spot elsewhere does not hide the point
    assert 120 <= for_display(values, 1, 7)[1, 7] <= 135
    for flat in (np.zeros((3, 3)), np.full((3, 3), 7.0)):
        assert not for_display(flat, 1, 1).any()
    dark = np.array([[0.0, 5.0], [9.0, 1.0]])       # the point is the darkest pixel: scaled to the brightest one
    assert for_display(dark, 0, 0)[1, 0] == 255
    image = {"point": 5, "values": values, "row": 1, "col": 7, "divisor": 4}
    card = for_card(image, 5)
    assert (card["width"], card["height"], card["row"], card["col"], card["divisor"]) == (9, 6, 1, 7, 4)
    assert for_card(image, 6) is None and for_card(None, 5) is None
    assert for_card({**image, "values": np.zeros((2, SETTINGS["picture_max_px"] + 1))}, 5) is None
    print(f"picture.py self-test passed ({len(card['png'])} characters for 9 x 6 pixels)")
