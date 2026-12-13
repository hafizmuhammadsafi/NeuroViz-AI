"""Safe upload handling: extension, size, real image decoding, dimension limits."""
import io
import os

from PIL import Image, ImageOps

MAX_BYTES = 8 * 1024 * 1024
MAX_SIDE = 8000
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}
ALLOWED_FORMAT = {"JPEG", "PNG"}


class ValidationError(ValueError):
    pass


def read_image(upload) -> Image.Image:
    ext = os.path.splitext((upload.filename or "").lower())[1]
    if ext not in ALLOWED_EXT:
        raise ValidationError("Unsupported file type. Please upload a JPG, JPEG or PNG image.")
    data = upload.file.read(MAX_BYTES + 1)  # never read more than the limit
    if not data:
        raise ValidationError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise ValidationError(f"File too large (limit {MAX_BYTES // (1024 * 1024)} MB).")
    try:
        Image.open(io.BytesIO(data)).verify()
        img = Image.open(io.BytesIO(data))
    except Exception:
        raise ValidationError("The file is not a valid image.")
    if img.format not in ALLOWED_FORMAT:
        raise ValidationError("Only JPEG and PNG images are supported.")
    if max(img.size) > MAX_SIDE:
        raise ValidationError(f"Image too large (max {MAX_SIDE}px per side).")
    img = ImageOps.exif_transpose(img)
    img.load()
    return img  # kept in memory only; never written to disk
