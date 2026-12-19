"""Tests for the upload validator and the in-memory trace store (no PyTorch needed)."""
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from app.utils import trace_store as ts
from app.utils.validation import MAX_BYTES, ValidationError, read_image


def _upload(name, data):
    return SimpleNamespace(filename=name, file=io.BytesIO(data))


def _img_bytes(fmt="PNG", size=(32, 20)):
    b = io.BytesIO()
    Image.new("RGB", size, (10, 120, 200)).save(b, format=fmt)
    return b.getvalue()


def test_read_image_accepts_png_and_jpeg():
    assert read_image(_upload("a.png", _img_bytes("PNG"))).size == (32, 20)
    assert read_image(_upload("b.JPG", _img_bytes("JPEG"))).size == (32, 20)


@pytest.mark.parametrize(
    "name,data",
    [
        ("x.gif", b"GIF89a"),  # wrong extension
        ("x.png", b""),  # empty
        ("x.png", b"definitely not an image"),  # not decodable
        ("x.png", _img_bytes("BMP")),  # extension says PNG, content is BMP
        ("x.png", b"0" * (MAX_BYTES + 1)),  # too large
    ],
)
def test_read_image_rejects_bad_uploads(name, data):
    with pytest.raises(ValidationError):
        read_image(_upload(name, data))


def test_trace_store_roundtrip_and_missing_key():
    s = ts.TraceStore()
    tid = s.put({"k": 1})
    assert s.get(tid) == {"k": 1}
    with pytest.raises(KeyError):
        s.get("missing")


def test_trace_store_expires_entries(monkeypatch):
    s = ts.TraceStore()
    now = [1000.0]
    monkeypatch.setattr(ts.time, "time", lambda: now[0])
    tid = s.put("data")
    now[0] += ts.TTL_SECONDS + 1
    with pytest.raises(KeyError):
        s.get(tid)


def test_trace_store_keeps_only_newest_entries(monkeypatch):
    s = ts.TraceStore()
    now = [1000.0]
    monkeypatch.setattr(ts.time, "time", lambda: now[0])
    ids = []
    for i in range(ts.MAX_TRACES + 3):
        now[0] += 1
        ids.append(s.put(i))
    with pytest.raises(KeyError):
        s.get(ids[0])  # oldest evicted
    assert s.get(ids[-1]) == ts.MAX_TRACES + 2
