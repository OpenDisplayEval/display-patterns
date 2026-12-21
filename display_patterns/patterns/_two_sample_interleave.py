"""Quad-link 2-sample interleave (2SI): division, identification pattern, decode.

The division follows ITU-R BT.2077-1 Part 1, Table 1-A5, counting lines
and samples from 0: even lines feed sub-images 1 and 2 and odd lines
feed 3 and 4, two consecutive samples at a time, so the frame repeats a
4x2 cell laid out ``1 1 2 2 / 3 3 4 4``. Each sub-image travels on its
own link; links 1 to 4 carry sub-images 1 to 4. A UHD frame divides into
four HD sub-images and a UHD-2 frame into four UHD sub-images (quad
12G); dividing each UHD-2 sub-image again yields BT.2077 Part 3's
sixteen HD sub-images, numbered intermediate-major.

A wrong link order moves pixels only within each 4x2 cell, so every
cell keeps two pixels of each link and every local average is
unchanged. No feature visible at viewing distance can reveal the order;
the pattern makes it visible at pixel scale and machine-readable
instead (§spec:catalog):

- an identity layer that differs per link: background color, the link
  number and name, the samples and lines it carries, and a count of
  pips, placed in the quadrant matching the link's slot in the cell;
- a common layer identical on every link (title band, cell key), which
  reads cleanly when assembled in any order;
- a check field of 1-pixel diagonals in the assembled frame, captioned
  directly above, which any wrong order breaks into a staircase, and one
  lit ID cell per link, which :func:`decode_link_order` reads back.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from display_patterns.patterns import _backend, _glyphs
from display_patterns.patterns._fills import _expand_colors, _validate_dtype

_LINKS = 4
# 2SI divides each line into groups of four samples, two per sub-image.
_SAMPLE_GROUP = 4

# Layout is drawn on a coarse grid of this many rows per sub-image, each
# coarse cell a square of whole pixels: an HD sub-image draws a font
# pixel as 4x4 pixels and a UHD sub-image as 8x8, so the labels keep
# their proportions across UHD and UHD-2.
_DESIGN_ROWS = 270
# Fractions of the sub-image height given to the title band (top) and
# where the check band (bottom) starts; the identity quadrants fill the
# rows between them.
_TITLE_FRACTION = 0.16
_CHECK_FRACTION = 0.76
# Fraction of a box left as margin around the text drawn into it.
_MARGIN_FRACTION = 0.12

# Diagonal spacing in the check field, in layout cells, so the lines sit
# the same fraction of the frame apart at any size: 32 pixels at UHD and
# 64 at UHD-2, far enough apart that a monitor scaling the frame to its
# panel shows separate lines instead of a fine texture. A wrong order
# shifts a slot's pixels by (2, 0), (0, 1) or (2, 1) samples and lines,
# which moves them across the diagonals by 2, -1 or 1; any period above 4
# keeps every such shift off the line.
_DIAGONAL_CELLS = 8

# Panel gray behind the common layer, as a fraction of full scale:
# distinct from the default fourth link's mid gray, and lit enough to
# read as signal where black could read as no signal.
_PANEL_LEVEL = 0.25
# Labels switch from white to black ink above this Rec. 709 luma, as a
# fraction of full scale.
_INK_LUMA_THRESHOLD = 0.5
_REC709_LUMA = (0.2126, 0.7152, 0.0722)

_DEFAULT_NAMES = ("RED", "GREEN", "BLUE", "GRAY 50%")
_SAMPLE_LABELS = ("SAMPLES 4M 4M+1", "SAMPLES 4M+2 4M+3") * 2
_LINE_LABELS = ("EVEN LINES",) * 2 + ("ODD LINES",) * 2
# Three short lines, because the caption shares the check field's column
# and one line would not fit its width.
_CHECK_CAPTION = ("ZOOM IN:", "UNBROKEN DIAGONALS", "= LINK ORDER OK")
_PIP = "#"

# Per-link palette indices into the coarse layout map.
_BG = 0
_BG_INK = 1
_WHITE = 2
_BLACK = 3
_PANEL = 4
_KEY = 5  # 5..8, one per link color
_KEY_INK = _KEY + _LINKS  # 9..12
_CHECK = _KEY_INK + _LINKS  # 13: overwritten by the diagonals

Rect = tuple[int, int, int, int]
"""``(row_start, row_stop, col_start, col_stop)``, stops exclusive."""


@dataclass(frozen=True)
class Layout:
    """Where each layer lands in a sub-image, in coarse-grid units.

    Deterministic from the sub-image size alone, so the renderer and
    :func:`decode_link_order` agree on every box.
    """

    width: int
    height: int
    scale: int
    rows: int
    cols: int
    title: Rect
    quadrants: tuple[Rect, Rect, Rect, Rect]
    check_band: Rect
    check_caption: Rect
    check_field: Rect
    key: tuple[Rect, ...]
    id_cells: tuple[Rect, ...]
    period: int

    def pixel_rect(self, rect: Rect) -> Rect:
        """Returns ``rect`` in sub-image pixels, clipped to the sub-image."""
        r0, r1, c0, c1 = rect
        s = self.scale
        return (
            min(r0 * s, self.height),
            min(r1 * s, self.height),
            min(c0 * s, self.width),
            min(c1 * s, self.width),
        )

    def pixel_centre(self, rect: Rect) -> tuple[int, int]:
        """Returns the ``(line, sample)`` sub-image pixel at ``rect``'s centre."""
        r0, r1, c0, c1 = self.pixel_rect(rect)
        return (r0 + r1) // 2, (c0 + c1) // 2


def layout_for(width: int, height: int) -> Layout:
    """Returns the layout of a ``width`` x ``height`` sub-image."""
    scale = max(1, height // _DESIGN_ROWS)
    rows = -(-height // scale)
    cols = -(-width // scale)
    title_stop = round(rows * _TITLE_FRACTION)
    check_start = round(rows * _CHECK_FRACTION)
    mid_row = (title_stop + check_start) // 2
    mid_col = cols // 2
    quadrants = (
        (title_stop, mid_row, 0, mid_col),
        (title_stop, mid_row, mid_col, cols),
        (mid_row, check_start, 0, mid_col),
        (mid_row, check_start, mid_col, cols),
    )

    margin = max(1, round((rows - check_start) * _MARGIN_FRACTION))
    top, bottom = check_start + margin, rows - margin
    third = cols // 3
    # The caption takes the top of the field's column at its smallest
    # magnification, padded by the margin _draw_lines keeps, so it reads as
    # the diagonals' label; the diagonals fill the rest.
    caption_text_rows = len(_CHECK_CAPTION) * _glyphs.CELL_HEIGHT
    caption_stop = top + math.ceil(caption_text_rows / (1 - _MARGIN_FRACTION))
    check_caption = (top, caption_stop, margin, third - margin)
    check_field = (caption_stop, bottom, margin, third - margin)

    # The key draws the 4x2 cell as two rows of two double-wide boxes,
    # one per sample pair, so its aspect matches the cell's.
    key_left, key_right = third + margin, 2 * third - margin
    key_h = (bottom - top) // 2
    key_w = min((key_right - key_left) // 2, 2 * key_h)
    key_left += (key_right - key_left - 2 * key_w) // 2
    key = tuple(
        (
            top + (slot // 2) * key_h,
            top + (slot // 2 + 1) * key_h,
            key_left + (slot % 2) * key_w,
            key_left + (slot % 2 + 1) * key_w,
        )
        for slot in range(_LINKS)
    )

    id_left, id_right = 2 * third + margin, cols - margin
    side = min(bottom - top, (id_right - id_left) // (_LINKS + 1))
    gap = side // _LINKS
    id_left += (id_right - id_left - _LINKS * side - (_LINKS - 1) * gap) // 2
    id_top = top + (bottom - top - side) // 2
    id_cells = tuple(
        (
            id_top,
            id_top + side,
            id_left + index * (side + gap),
            id_left + index * (side + gap) + side,
        )
        for index in range(_LINKS)
    )
    return Layout(
        width=width,
        height=height,
        scale=scale,
        rows=rows,
        cols=cols,
        title=(0, title_stop, 0, cols),
        quadrants=quadrants,
        check_band=(check_start, rows, 0, cols),
        check_caption=check_caption,
        check_field=check_field,
        key=key,
        id_cells=id_cells,
        period=_DIAGONAL_CELLS * scale,
    )


def _validate_frame_size(width: int, height: int) -> None:
    if width % _SAMPLE_GROUP:
        raise ValueError(
            f"frame width {width} is not a multiple of 4: 2SI divides each line "
            f"into groups of four samples. Use a width such as 3840 or 7680."
        )
    if height % 2:
        raise ValueError(
            f"frame height {height} is not even: 2SI sends even and odd lines "
            f"to different links. Use a height such as 2160 or 4320."
        )


def split_2si(frame: Any) -> list[Any]:
    """Divides ``frame`` into its four 2SI sub-images, link 1 first.

    Sub-image 1 carries samples 4M and 4M+1 of every even line, 2 carries
    4M+2 and 4M+3 of even lines, and 3 and 4 carry the same samples of
    odd lines (BT.2077-1 Table 1-A5). Each is half the frame's width and
    height. Split a UHD-2 sub-image again for the sixteen-link HD
    division; flattening the result in order numbers the links as
    BT.2077 Part 3 does.

    Parameters
    ----------
    frame : array
        ``(height, width, ...)`` on any backend; trailing axes such as
        channels pass through.

    Returns
    -------
    list
        Four ``(height // 2, width // 2, ...)`` arrays on the frame's
        backend.

    Raises
    ------
    ValueError
        If the width is not a multiple of 4 or the height is odd.
    """
    height, width = int(frame.shape[0]), int(frame.shape[1])
    _validate_frame_size(width, height)
    rest = tuple(frame.shape[2:])
    # Line = 2N + parity, sample = 4M + 2 * pair_slot + within_pair.
    grid = frame.reshape(height // 2, 2, width // 4, 2, 2, *rest)
    return [
        grid[:, parity, :, pair_slot].reshape(height // 2, width // 2, *rest)
        for parity in (0, 1)
        for pair_slot in (0, 1)
    ]


def assemble_2si(links: Sequence[Any], *, xp: Any = np) -> Any:
    """Interleaves four 2SI sub-images, link 1 first, into one frame.

    The inverse of :func:`split_2si`. Pass the links in the order a
    receiver assembles them to preview what it displays.

    Parameters
    ----------
    links : sequence of array
        Four equally sized ``(height, width, ...)`` arrays.
    xp : namespace, optional
        The links' array namespace (numpy default).

    Returns
    -------
    array
        ``(2 * height, 2 * width, ...)`` on ``xp``.

    Raises
    ------
    ValueError
        If there are not four links, they differ in shape, or their
        width is odd.
    """
    if len(links) != _LINKS:
        raise ValueError(
            f"2SI assembly takes four sub-images, one per link; got {len(links)}."
        )
    shape = tuple(links[0].shape)
    if any(tuple(link.shape) != shape for link in links):
        raise ValueError("2SI assembly takes four sub-images of the same shape.")
    height, width, rest = shape[0], shape[1], shape[2:]
    _validate_frame_size(2 * width, 2 * height)
    pairs = [link.reshape(height, width // 2, 2, *rest) for link in links]
    by_parity = [
        xp.stack([pairs[2 * parity], pairs[2 * parity + 1]], 2) for parity in (0, 1)
    ]
    return xp.stack(by_parity, 1).reshape(2 * height, 2 * width, *rest)


def _ink(color: np.ndarray, code_max: int) -> np.ndarray:
    """Returns the label ink, white or black, that contrasts with ``color``."""
    luma = float(np.dot(color / code_max, _REC709_LUMA))
    return np.full(3, code_max if luma < _INK_LUMA_THRESHOLD else 0)


def _draw_lines(
    canvas: np.ndarray, box: Rect, lines: Sequence[tuple[str, int]], ink: int
) -> None:
    """Draws ``lines`` of ``(text, size)`` centred in ``box`` of ``canvas``.

    Each line's glyphs are ``size`` times the largest common magnification
    that fits every line in the box.
    """
    r0, r1, c0, c1 = box
    margin = max(0, round(min(r1 - r0, c1 - c0) * _MARGIN_FRACTION / 2))
    r0, r1, c0, c1 = r0 + margin, r1 - margin, c0 + margin, c1 - margin
    units_h = sum(_glyphs.CELL_HEIGHT * size for _, size in lines)
    units_w = max(_glyphs.CELL_WIDTH * len(text) * size for text, size in lines)
    mag = min((r1 - r0) // units_h, (c1 - c0) // units_w) if r1 > r0 else 0
    if mag < 1:
        raise ValueError(
            "the frame is too small to draw the 2SI labels. Use a frame of at "
            "least 1920x1080."
        )
    top = r0 + (r1 - r0 - units_h * mag) // 2
    for text, size in lines:
        m = mag * size
        bitmap = _glyphs.render_text(text).repeat(m, axis=0).repeat(m, axis=1)
        left = c0 + (c1 - c0 - bitmap.shape[1]) // 2
        region = canvas[top : top + bitmap.shape[0], left : left + bitmap.shape[1]]
        region[bitmap] = ink
        top += bitmap.shape[0]


def _fill(canvas: np.ndarray, box: Rect, value: int) -> None:
    r0, r1, c0, c1 = box
    canvas[r0:r1, c0:c1] = value


def _draw_maps(layout: Layout, names: Sequence[str], title: str) -> np.ndarray:
    """Returns the ``(4, rows, cols)`` palette-index map of each link.

    Drawn host-side from parameters alone at coarse resolution, a few
    hundred kilobytes; the full-resolution frame is built on the
    caller's backend from it (§spec:backend-portability).
    """
    maps = np.full((_LINKS, layout.rows, layout.cols), _BG, dtype=np.int32)
    for link, canvas in enumerate(maps):
        _fill(canvas, layout.title, _PANEL)
        _draw_lines(canvas, layout.title, [(title, 1)], _WHITE)

        identity = [
            (f"LINK {link + 1}", 3),
            (names[link], 1),
            (_SAMPLE_LABELS[link], 1),
            (_LINE_LABELS[link], 1),
            (" ".join(_PIP * (link + 1)), 1),
        ]
        _draw_lines(canvas, layout.quadrants[link], identity, _BG_INK)

        _fill(canvas, layout.check_band, _PANEL)
        _draw_lines(
            canvas, layout.check_caption, [(line, 1) for line in _CHECK_CAPTION], _WHITE
        )
        _fill(canvas, layout.check_field, _CHECK)
        for slot, box in enumerate(layout.key):
            _fill(canvas, box, _KEY + slot)
            _draw_lines(canvas, box, [(str(slot + 1), 1)], _KEY_INK + slot)
        for index, box in enumerate(layout.id_cells):
            _fill(canvas, box, _WHITE if index == link else _BLACK)
    return maps


def _palettes(colors: np.ndarray, code_max: int) -> np.ndarray:
    """Returns the ``(4, 14, 3)`` palette of each link, indexed as the maps are."""
    white = np.full(3, code_max)
    black = np.zeros(3, dtype=np.int64)
    panel = np.full(3, round(code_max * _PANEL_LEVEL))
    shared = [white, black, panel, *colors, *(_ink(c, code_max) for c in colors), panel]
    return np.stack(
        [np.stack([color, _ink(color, code_max), *shared]) for color in colors]
    ).astype(np.int64)


def _normalize_names(link_names: Sequence[str] | None, colors: np.ndarray) -> list[str]:
    if link_names is None:
        return [" ".join(str(int(v)) for v in color) for color in colors]
    if len(link_names) != _LINKS:
        raise ValueError(
            f"link_names takes four names, one per link; got {len(link_names)}."
        )
    names = [name.upper() for name in link_names]
    for name in names:
        missing = _glyphs.unsupported(name)
        if missing:
            raise ValueError(
                f"the label font cannot draw {missing!r} in link name {name!r}. "
                f"Use letters, digits, spaces and + - . : % / =."
            )
    return names


def quad_link_2si(
    *,
    width: int,
    height: int,
    bit_depth: int,
    link_colors: ArrayLike | None = None,
    link_names: Sequence[str] | None = None,
    frame: int = 0,
    xp: Any = np,
    device: Any = None,
    dtype: Any = None,
) -> Any:
    """Renders the assembled frame of a quad-link 2SI identification pattern.

    Each link, as :func:`split_2si` divides it, shows its own background
    color, link number and name, the samples and lines it carries, and
    a count of pips, in the quadrant matching its slot in the 4x2 cell.
    A title band and a key of the cell are identical on every link, so
    they read cleanly assembled in any order. At the bottom, a field of
    1-pixel diagonals stays unbroken only in the correct link order, and
    one lit ID cell per link lets :func:`decode_link_order` report the
    order a receiver used.

    Parameters
    ----------
    width, height : int
        Assembled frame size: 3840x2160 for UHD over four HD links,
        7680x4320 for UHD-2 over four UHD links.
    bit_depth : int
        Stated bit depth; code values are validated against it.
    link_colors : ArrayLike, optional
        Four RGB code values, one per link. Defaults to full-scale red,
        green and blue and a mid gray at half scale, which sum to a
        neutral and keep every link visibly lit.
    link_names : sequence of str, optional
        Four names drawn under each link number. Defaults to the color
        names with the default colors, and to the code values with
        caller colors.
    frame : int, optional
        Frame index. A still, this pattern ignores it.
    xp : namespace, optional
        Array namespace to render through (numpy default).
    device : optional
        Device placement for ``xp`` backends that take one.
    dtype : optional
        Output dtype, defaulting to ``uint16``; any dtype carrying
        ``bit_depth`` exactly is accepted.

    Returns
    -------
    array
        ``(height, width, 3)`` on ``xp``, of ``dtype``.

    Raises
    ------
    ValueError
        If the frame does not divide by 2SI or is too small for its
        labels, the colors or names are not four, a name holds a
        character the label font lacks, or ``dtype`` cannot represent
        ``bit_depth``.
    ColorRangeError
        If a link color falls outside the stated bit depth's range.
    """
    del frame  # a still ignores the frame index (§spec:render-model)
    _validate_frame_size(width, height)
    code_max = 2**bit_depth - 1
    if link_colors is None:
        half = (code_max + 1) // 2
        colors = np.array(
            [[code_max, 0, 0], [0, code_max, 0], [0, 0, code_max], [half] * 3]
        )
        names = list(_DEFAULT_NAMES) if link_names is None else link_names
    else:
        colors = np.asarray(link_colors)
        if colors.shape != (_LINKS, 3):
            raise ValueError(
                f"link_colors takes four RGB colors, one per link; got shape "
                f"{colors.shape}."
            )
        names = link_names
    colors = _expand_colors(colors, bit_depth).astype(np.int64)
    names = _normalize_names(names, colors)
    if dtype is None:
        dtype = xp.uint16
    _validate_dtype(xp, dtype, bit_depth)

    layout = layout_for(width // 2, height // 2)
    title = f"2SI {width}X{height} {bit_depth}-BIT"
    maps = _backend.asarray(xp, _draw_maps(layout, names, title), device)
    palettes = _backend.astype(
        _backend.asarray(xp, _palettes(colors, code_max), device), dtype
    )

    # Every assembled pixel belongs to one link (its slot in the 4x2 cell)
    # at one sub-image coordinate, both separable by axis, so the frame is
    # one gather from the links' maps and one from their palettes.
    samples = _backend.arange(xp, width, xp.int32, device).reshape(1, width)
    lines = _backend.arange(xp, height, xp.int32, device).reshape(height, 1)
    slot = 2 * (lines % 2) + (samples // 2) % 2
    sub_line = (lines // 2) // layout.scale
    sub_sample = (2 * (samples // _SAMPLE_GROUP) + samples % 2) // layout.scale
    index = maps[slot, sub_line, sub_sample]
    base = palettes[slot, index]

    # The diagonals are drawn in assembled coordinates, so each link
    # carries a different subset of them and only the correct order
    # rejoins them.
    on_diagonal = (samples - lines) % layout.period == 0
    check = xp.where(on_diagonal[..., None], palettes[0, _WHITE], palettes[0, _PANEL])
    return xp.where((index == _CHECK)[..., None], check, base)


def decode_link_order(frame: Any, *, bit_depth: int) -> tuple[int | None, ...]:
    """Reads which link landed in each 2SI slot of an assembled frame.

    Samples the centre of every link's ID cells in every slot, in one
    device-to-host transfer, and thresholds at half scale. A correctly
    assembled frame decodes to ``(1, 2, 3, 4)``.

    Parameters
    ----------
    frame : array
        ``(height, width, 3)`` assembled :func:`quad_link_2si` frame, on
        any backend, as rendered or captured without resampling.
    bit_depth : int
        Bit depth the frame's code values are stated at.

    Returns
    -------
    tuple
        The link number found in slots 1 to 4, or ``None`` for a slot
        whose ID cells do not show exactly one lit cell, such as a
        missing link.
    """
    height, width = int(frame.shape[0]), int(frame.shape[1])
    _validate_frame_size(width, height)
    layout = layout_for(width // 2, height // 2)
    rows: list[int] = []
    cols: list[int] = []
    for slot in range(_LINKS):
        parity, pair_slot = divmod(slot, 2)
        for cell in layout.id_cells:
            line, sample = layout.pixel_centre(cell)
            rows.append(2 * line + parity)
            cols.append(_SAMPLE_GROUP * (sample // 2) + 2 * pair_slot + sample % 2)
    samples = _backend.to_host(frame[rows, cols]).astype(np.float64)
    lit = samples.mean(axis=-1) >= (2**bit_depth - 1) / 2
    decoded: list[int | None] = []
    for cells in lit.reshape(_LINKS, _LINKS):
        found = np.flatnonzero(cells)
        decoded.append(int(found[0]) + 1 if found.size == 1 else None)
    return tuple(decoded)
