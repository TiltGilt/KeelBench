import base64
import io

import numpy as np
from PIL import Image

CLOSEUP_SIDE = 1024
VIEW_MIN, VIEW_MAX = 512, 768
SHEET_TILE = 384


def png_data_url(image: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(image).decode("ascii")


def data_url(image: bytes) -> str:
    kind = "jpeg" if image.startswith(b"\xff\xd8") else "png"
    return f"data:image/{kind};base64," + base64.b64encode(image).decode("ascii")


def to_jpeg(image: Image.Image | bytes) -> bytes:
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=90, subsampling=0)
    return buffer.getvalue()


def zoomed_views(grid: bytes, columns: int = 2, rows: int = 2) -> list[bytes]:
    image = Image.open(io.BytesIO(grid)).convert("RGB")
    pixels = np.asarray(image)
    width, height = image.width // columns, image.height // rows
    boxes: list[tuple[int, int, int, int] | None] = []
    for row in range(rows):
        for column in range(columns):
            top, left = row * height, column * width
            mask = (pixels[top:top + height, left:left + width] < 250).any(axis=2)
            ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
            boxes.append((left + int(xs[0]), top + int(ys[0]), left + int(xs[-1]) + 1, top + int(ys[-1]) + 1)
                         if ys.size else None)
    sides = [max(box[2] - box[0], box[3] - box[1]) for box in boxes if box is not None]
    side = min(min(width, height), int(max(sides, default=min(width, height)) * 1.16) + 2)
    output = min(VIEW_MAX, max(VIEW_MIN, side))
    views = []
    for index, box in enumerate(boxes):
        row, column = divmod(index, columns)
        tile_left, tile_top = column * width, row * height
        center_x = (box[0] + box[2]) // 2 if box else tile_left + width // 2
        center_y = (box[1] + box[3]) // 2 if box else tile_top + height // 2
        left = min(max(center_x - side // 2, tile_left), tile_left + width - side)
        top = min(max(center_y - side // 2, tile_top), tile_top + height - side)
        crop = image.crop((left, top, left + side, top + side))
        if side != output:
            crop = crop.resize((output, output), Image.Resampling.LANCZOS)
        views.append(to_jpeg(crop))
    return views


def view_sheet(views: list[bytes]) -> bytes:
    gap = 6
    sheet = Image.new("RGB", (2 * SHEET_TILE + gap, 2 * SHEET_TILE + gap), (200, 200, 200))
    for index, view in enumerate(views):
        row, column = divmod(index, 2)
        tile = Image.open(io.BytesIO(view)).convert("RGB").resize((SHEET_TILE, SHEET_TILE), Image.Resampling.LANCZOS)
        sheet.paste(tile, (column * (SHEET_TILE + gap), row * (SHEET_TILE + gap)))
    return to_jpeg(sheet)


def object_closeup(image: bytes) -> bytes | None:
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    small = np.asarray(photo.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    mask = np.sqrt(((small - np.median(border, axis=0)) ** 2).sum(axis=2)) > 30.0
    if not 0.002 < mask.mean() < 0.9:
        return None
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    pad = 0.08 * max(int(xs[-1] - xs[0]), int(ys[-1] - ys[0]))
    left, right = max(0.0, xs[0] - pad) / 256, min(256.0, xs[-1] + 1 + pad) / 256
    top, bottom = max(0.0, ys[0] - pad) / 256, min(256.0, ys[-1] + 1 + pad) / 256
    if (right - left) * (bottom - top) > 0.6:
        return None
    crop = photo.crop((int(left * photo.width), int(top * photo.height),
                       int(right * photo.width), int(bottom * photo.height)))
    scale = CLOSEUP_SIDE / max(crop.size)
    return to_jpeg(crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                               Image.Resampling.LANCZOS))


# Photo close-ups (pipeline.Pipeline.photo_views): the rewrite close-ups on the photo's own background colour, each shown beside
# a square crop of the photo around the object. Used only from the round pipeline.PAIR_STEP + 1 on.
PAIR_WHITE_MIN = 245  # a photo background with every channel at or above this counts as white: no painted views
PAIR_GAP = 6  # white pixels between the photo crop and the module view in a pair
PAIR_MARGIN = 1.16  # the square crop's side over the object's larger extent (the close-ups' own framing factor)


def photo_background(image: bytes) -> str | None:
    """The photo's background colour as 'rrggbb': the per-channel median of a border band (1.6% of the shorter side, at least
    8 px) all round the photo; None when it is white or nearly so (every channel >= PAIR_WHITE_MIN)."""
    rgb = np.asarray(Image.open(io.BytesIO(image)).convert("RGB"))
    band = max(8, round(0.016 * min(rgb.shape[0], rgb.shape[1])))
    edge = np.concatenate([rgb[:band].reshape(-1, 3), rgb[-band:].reshape(-1, 3),
                           rgb[:, :band].reshape(-1, 3), rgb[:, -band:].reshape(-1, 3)])
    colour = [int(round(float(v))) for v in np.median(edge, axis=0)]
    if min(colour) >= PAIR_WHITE_MIN:
        return None
    return "".join(f"{min(255, max(0, v)):02x}" for v in colour)


def _padded_square(image: Image.Image, fill: tuple[int, int, int]) -> Image.Image:
    side = max(image.size)
    if image.width == image.height:
        return image
    square = Image.new("RGB", (side, side), fill)
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return square


def photo_square(image: bytes) -> Image.Image:
    """A square crop of the photo around the object (the object's larger extent x PAIR_MARGIN, centred, kept inside the photo),
    found as in object_closeup (pixels far from the border's median colour on a 256 x 256 copy); the whole photo, padded to a
    square with that colour, when no object is found or it fills the photo."""
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    small = np.asarray(photo.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    ref = np.median(np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]]), axis=0)
    fill = tuple(int(round(float(v))) for v in ref)
    mask = np.sqrt(((small - ref) ** 2).sum(axis=2)) > 30.0
    if not 0.002 < mask.mean() < 0.95:
        return _padded_square(photo, fill)
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    side = min(256.0, max(float(xs[-1] - xs[0] + 1), float(ys[-1] - ys[0] + 1)) * PAIR_MARGIN + 2)
    cx, cy = (xs[0] + xs[-1] + 1) / 2, (ys[0] + ys[-1] + 1) / 2
    left = min(max(0.0, cx - side / 2), 256.0 - side)
    top = min(max(0.0, cy - side / 2), 256.0 - side)
    kx, ky = photo.width / 256, photo.height / 256
    crop = photo.crop((round(left * kx), round(top * ky), round((left + side) * kx), round((top + side) * ky)))
    return _padded_square(crop, fill)


def painted_views(grid: bytes, paint: bytes, columns: int = 2, rows: int = 2) -> list[bytes]:
    """zoomed_views' four close-ups, framed on `grid` (the white render) exactly as zoomed_views frames them, but cut from
    `paint` (the same views rendered on another background). painted_views(grid, grid) == zoomed_views(grid)."""
    image = Image.open(io.BytesIO(grid)).convert("RGB")
    painted = Image.open(io.BytesIO(paint)).convert("RGB")
    if painted.size != image.size:
        raise ValueError(f"painted render {painted.size} != white render {image.size}")
    pixels = np.asarray(image)
    width, height = image.width // columns, image.height // rows
    boxes: list[tuple[int, int, int, int] | None] = []
    for row in range(rows):
        for column in range(columns):
            top, left = row * height, column * width
            mask = (pixels[top:top + height, left:left + width] < 250).any(axis=2)
            ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
            boxes.append((left + int(xs[0]), top + int(ys[0]), left + int(xs[-1]) + 1, top + int(ys[-1]) + 1)
                         if ys.size else None)
    sides = [max(box[2] - box[0], box[3] - box[1]) for box in boxes if box is not None]
    side = min(min(width, height), int(max(sides, default=min(width, height)) * 1.16) + 2)
    output = min(VIEW_MAX, max(VIEW_MIN, side))
    views = []
    for index, box in enumerate(boxes):
        row, column = divmod(index, columns)
        tile_left, tile_top = column * width, row * height
        center_x = (box[0] + box[2]) // 2 if box else tile_left + width // 2
        center_y = (box[1] + box[3]) // 2 if box else tile_top + height // 2
        left = min(max(center_x - side // 2, tile_left), tile_left + width - side)
        top = min(max(center_y - side // 2, tile_top), tile_top + height - side)
        crop = painted.crop((left, top, left + side, top + side))
        if side != output:
            crop = crop.resize((output, output), Image.Resampling.LANCZOS)
        views.append(to_jpeg(crop))
    return views


def photo_pair(square: Image.Image, view: bytes) -> bytes:
    """One close-up as a pair: the photo crop `square` on the left, the module view on the right, both at the view's height,
    PAIR_GAP white pixels between them."""
    right = Image.open(io.BytesIO(view)).convert("RGB")
    size = right.height
    sheet = Image.new("RGB", (2 * size + PAIR_GAP, size), (255, 255, 255))
    sheet.paste(square.resize((size, size), Image.Resampling.LANCZOS), (0, 0))
    sheet.paste(right if right.width == size else right.resize((size, size), Image.Resampling.LANCZOS), (size + PAIR_GAP, 0))
    return to_jpeg(sheet)
