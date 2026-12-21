"""Quad-link 2-sample interleave (2SI) identification pattern (§spec:catalog).

The division follows ITU-R BT.2077-1 Part 1 Table 1-A5: even lines feed
sub-images 1 and 2, odd lines 3 and 4, two consecutive samples at a
time. The pattern makes each link distinct on its own, keeps a common
layer identical on every link, and carries a pixel-scale check field
and a machine-readable link number that a wrong assembly order breaks.
"""

import itertools
from typing import Any

import numpy as np
import pytest

from display_patterns import (
    ColorRangeError,
    assemble_2si,
    decode_link_order,
    quad_link_2si,
    split_2si,
)
from display_patterns.patterns._two_sample_interleave import layout_for
from tests.conftest import assert_backend_matches_numpy

# The smallest frame the labels fit at their minimum size, and the
# cheapest that exercises the whole layout.
HD_WIDTH, HD_HEIGHT = 1920, 1080
CODE_MAX_12 = 4095


def _coordinate_frame(width: int, height: int) -> np.ndarray:
    """A frame whose pixels carry their own (line, sample) coordinates."""
    lines, samples = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    return np.stack([lines, samples, np.zeros_like(lines)], axis=-1)


def _dominant_share(link: np.ndarray, color: object) -> float:
    """The fraction of ``link``'s pixels at exactly ``color``."""
    return float(np.all(link == np.asarray(color), axis=-1).mean())


def _render(**kwargs: Any) -> np.ndarray:
    return quad_link_2si(width=HD_WIDTH, height=HD_HEIGHT, bit_depth=12, **kwargs)


class TestDivision:
    """``split_2si`` and ``assemble_2si`` implement BT.2077 Table 1-A5."""

    def test_split_follows_the_standard_sample_and_line_mapping(self) -> None:
        """Sub-image 1 takes samples 4M, 4M+1 of line 2N; 2 takes 4M+2,
        4M+3 of line 2N; 3 and 4 take the same samples of line 2N+1."""
        frame = _coordinate_frame(16, 8)
        links = split_2si(frame)

        assert len(links) == 4
        for link in links:
            assert link.shape == (4, 8, 3)
        line_offset = (0, 0, 1, 1)
        sample_offset = (0, 2, 0, 2)
        for index, link in enumerate(links):
            for n in range(4):
                for mapped in range(8):
                    m, pair = divmod(mapped, 2)
                    assert link[n, mapped, 0] == 2 * n + line_offset[index]
                    assert link[n, mapped, 1] == 4 * m + sample_offset[index] + pair

    def test_assemble_inverts_split(self) -> None:
        """Assembling the four sub-images in order restores the frame."""
        frame = _coordinate_frame(16, 8)

        np.testing.assert_array_equal(assemble_2si(split_2si(frame)), frame)

    def test_split_accepts_a_single_plane(self) -> None:
        """A two-dimensional plane divides like a three-channel frame."""
        plane = _coordinate_frame(8, 4)[..., 1]

        assert [link.shape for link in split_2si(plane)] == [(2, 4)] * 4

    def test_two_level_split_numbers_sixteen_links_as_bt2077_part_3(self) -> None:
        """Dividing an 8K frame, then each 4K intermediate, numbers the
        16 HD sub-images intermediate-major (BT.2077-1 Part 3 Fig. 3-3):
        line 0 reads 1 1 5 5 2 2 6 6 and line 1 reads 9 9 13 13 10 10
        14 14."""
        frame = _coordinate_frame(16, 8)
        sixteen = [hd for uhd in split_2si(frame) for hd in split_2si(uhd)]
        owner = np.zeros((8, 16), dtype=int)
        for number, hd in enumerate(sixteen, start=1):
            owner[hd[..., 0], hd[..., 1]] = number

        assert owner[0, :8].tolist() == [1, 1, 5, 5, 2, 2, 6, 6]
        assert owner[1, :8].tolist() == [9, 9, 13, 13, 10, 10, 14, 14]

    def test_rejects_a_width_that_is_not_a_multiple_of_four(self) -> None:
        """2SI moves sample pairs to two sub-images, so the width has to
        divide into groups of four."""
        with pytest.raises(ValueError, match="multiple of 4"):
            split_2si(np.zeros((8, 10, 3)))

    def test_rejects_an_odd_height(self) -> None:
        """Even and odd lines feed different sub-images, so the height
        has to be even."""
        with pytest.raises(ValueError, match="even"):
            split_2si(np.zeros((7, 16, 3)))

    def test_assemble_rejects_other_than_four_sub_images(self) -> None:
        """Assembly needs exactly four equally sized sub-images."""
        with pytest.raises(ValueError, match="four"):
            assemble_2si([np.zeros((4, 8, 3))] * 3)


class TestPattern:
    """``quad_link_2si`` renders a distinct, labeled image on each link."""

    @pytest.mark.parametrize(
        ("width", "height"), [(3840, 2160), (7680, 4320)], ids=["UHD", "UHD-2"]
    )
    def test_renders_uhd_and_uhd2(self, width: int, height: int) -> None:
        """UHD divides into four HD links and UHD-2 into four UHD links."""
        frame = quad_link_2si(width=width, height=height, bit_depth=10)

        assert frame.shape == (height, width, 3)
        assert frame.dtype == np.uint16
        assert [link.shape for link in split_2si(frame)] == [
            (height // 2, width // 2, 3)
        ] * 4

    def test_every_link_is_distinct(self) -> None:
        """Viewed alone, no link shows the same image as another."""
        links = split_2si(_render())

        for first, second in itertools.combinations(links, 2):
            assert not np.array_equal(first, second)

    def test_default_link_colors_are_red_green_blue_and_mid_gray(self) -> None:
        """Each link's dominant color is its identity color at exact code
        values; the fourth is a mid gray, so no link reads as an absent
        signal."""
        half = (CODE_MAX_12 + 1) // 2
        expected = [
            (CODE_MAX_12, 0, 0),
            (0, CODE_MAX_12, 0),
            (0, 0, CODE_MAX_12),
            (half, half, half),
        ]
        for link, color in zip(split_2si(_render()), expected, strict=True):
            assert _dominant_share(link, color) > 0.5

    def test_link_colors_average_to_neutral(self) -> None:
        """The four default colors sum to equal R, G and B, so a correct
        or incorrect assembly reads neutral at viewing distance."""
        frame = _render().astype(np.int64)
        layout = layout_for(HD_WIDTH // 2, HD_HEIGHT // 2)
        r0, _r1, c0, _c1 = layout.pixel_rect(layout.quadrants[0])
        # A 4x2 cell at the top-left of link 1's quadrant, clear of text.
        cell = frame[2 * r0 : 2 * r0 + 2, 2 * c0 : 2 * c0 + 4].reshape(-1, 3)
        totals = cell.sum(axis=0)

        assert totals[0] == totals[1] == totals[2]

    def test_common_layer_is_identical_on_every_link(self) -> None:
        """The title band carries the same pixels on all four links, so
        it reads cleanly when assembled in any order."""
        links = split_2si(_render())
        layout = layout_for(HD_WIDTH // 2, HD_HEIGHT // 2)
        r0, r1, c0, c1 = layout.pixel_rect(layout.title)

        for link in links[1:]:
            np.testing.assert_array_equal(link[r0:r1, c0:c1], links[0][r0:r1, c0:c1])

    @pytest.mark.parametrize(("width", "height"), [(1920, 1080), (3840, 2160)])
    def test_check_caption_sits_directly_above_the_diagonals(
        self, width: int, height: int
    ) -> None:
        """The caption telling the viewer to zoom into the diagonals sits
        right above them, spanning the same columns, so it reads as theirs."""
        layout = layout_for(width // 2, height // 2)
        cr0, cr1, cc0, cc1 = layout.check_caption
        fr0, _fr1, fc0, fc1 = layout.check_field
        br0, _br1, _bc0, _bc1 = layout.check_band

        assert (cc0, cc1) == (fc0, fc1)
        assert cr1 == fr0
        assert br0 <= cr0 < cr1

    def test_check_caption_is_drawn_identically_on_every_link(self) -> None:
        """The caption is common layer: white ink, the same on all four
        links, so it reads cleanly in any assembly order."""
        links = split_2si(_render())
        layout = layout_for(HD_WIDTH // 2, HD_HEIGHT // 2)
        r0, r1, c0, c1 = layout.pixel_rect(layout.check_caption)
        box = links[0][r0:r1, c0:c1]

        assert np.any(np.all(box == CODE_MAX_12, axis=-1))
        for link in links[1:]:
            np.testing.assert_array_equal(link[r0:r1, c0:c1], box)

    def test_still_ignores_the_frame_index(self) -> None:
        """The pattern is a still: every frame index renders the same."""
        np.testing.assert_array_equal(_render(frame=0), _render(frame=99))

    def test_accepts_caller_colors_and_names(self) -> None:
        """A caller's four colors arrive unmodified as the link colors."""
        colors = [[100, 0, 0], [0, 200, 0], [0, 0, 300], [400, 400, 400]]
        names = ["one", "two", "three", "four"]
        links = split_2si(_render(link_colors=colors, link_names=names))

        for link, color in zip(links, colors, strict=True):
            assert _dominant_share(link, color) > 0.5

    def test_rejects_other_than_four_colors(self) -> None:
        """One color per link: three is an error, not an expansion."""
        with pytest.raises(ValueError, match="four"):
            _render(link_colors=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    def test_rejects_a_color_outside_the_bit_depth(self) -> None:
        """Link colors are validated against the stated bit depth."""
        with pytest.raises(ColorRangeError):
            _render(link_colors=[[4096, 0, 0]] * 4)

    def test_rejects_a_name_the_font_cannot_draw(self) -> None:
        """A label character outside the built-in font is refused rather
        than drawn as a blank."""
        with pytest.raises(ValueError, match="cannot draw"):
            _render(link_names=["RED", "GREEN", "BLUE", "GRAY~"])

    def test_rejects_a_frame_too_small_for_its_labels(self) -> None:
        """A frame whose labels cannot be drawn at one glyph pixel per
        pixel is refused."""
        with pytest.raises(ValueError, match="too small"):
            quad_link_2si(width=64, height=32, bit_depth=10)

    def test_rejects_a_dtype_narrower_than_the_bit_depth(self) -> None:
        """Exactness is checked against the stated output dtype."""
        with pytest.raises(ValueError, match="cannot represent"):
            _render(dtype=np.uint8)

    def test_renders_identically_under_torch(self) -> None:
        """Torch renders the same code values as numpy."""
        assert_backend_matches_numpy(
            quad_link_2si, width=HD_WIDTH, height=HD_HEIGHT, bit_depth=12
        )


class TestOrderCheck:
    """A wrong assembly order is detectable by eye and by decoder."""

    def test_decodes_the_correct_order(self) -> None:
        """A correctly assembled frame decodes to links 1, 2, 3, 4."""
        assert decode_link_order(_render(), bit_depth=12) == (1, 2, 3, 4)

    def test_decodes_every_wrong_order(self) -> None:
        """Whatever order a receiver assembles the links in, the decoder
        reports which link landed in each slot."""
        links = split_2si(_render())

        for order in itertools.permutations(range(4)):
            assembled = assemble_2si([links[index] for index in order])
            decoded = decode_link_order(assembled, bit_depth=12)
            assert decoded == tuple(index + 1 for index in order)

    def test_reports_a_missing_link_as_none(self) -> None:
        """A slot that carries no signal decodes to ``None``."""
        links = split_2si(_render())
        links[2] = np.zeros_like(links[2])

        assert decode_link_order(assemble_2si(links), bit_depth=12) == (1, 2, None, 4)

    def test_diagonals_sit_the_same_fraction_of_the_frame_apart(self) -> None:
        """The diagonals are spaced in layout cells, so a monitor that
        scales UHD-2 down to its panel still shows them as separate lines
        rather than a fine texture: 32 pixels apart at UHD, 64 at UHD-2."""
        uhd = layout_for(3840 // 2, 2160 // 2)
        uhd2 = layout_for(7680 // 2, 4320 // 2)

        assert uhd.period == 32
        assert uhd2.period == 2 * uhd.period

    def test_diagonals_are_unbroken_only_in_the_correct_order(self) -> None:
        """The check field draws 1-pixel diagonals in the assembled
        frame. Every one of the 23 wrong orders moves some pixels off
        them, which reads as a broken staircase under a loupe."""
        layout = layout_for(HD_WIDTH // 2, HD_HEIGHT // 2)
        r0, r1, c0, c1 = layout.pixel_rect(layout.check_field)
        rows, cols = slice(2 * r0, 2 * r1), slice(2 * c0, 2 * c1)
        links = split_2si(_render())
        expected = assemble_2si(links)[rows, cols]

        for order in itertools.permutations(range(4)):
            field = assemble_2si([links[index] for index in order])[rows, cols]
            if order == (0, 1, 2, 3):
                lit = field[..., 0] == CODE_MAX_12
                lines, samples = np.nonzero(lit)
                on_diagonal = (samples + 2 * c0 - lines - 2 * r0) % layout.period == 0
                assert lit.any()
                assert on_diagonal.all()
            else:
                assert not np.array_equal(field, expected)
