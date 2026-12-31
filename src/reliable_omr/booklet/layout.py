"""Versioned booklet page geometry, loaded from data rather than hardcoded."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

import numpy as np


DEFAULT_LAYOUT_PATH = Path(__file__).with_name("layouts") / "pecta_a4_cross_v1.json"

# Corner order used everywhere: clockwise from the top left.
CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")
SIDES = ("odd", "even")


class BookletLayoutError(ValueError):
    """Raised when a booklet layout file is missing or inconsistent."""


@dataclass(frozen=True)
class Region:
    """A named rectangle in canonical pixels."""

    role: str
    x: int
    y: int
    width: int
    height: int

    @property
    def centre(self) -> Tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            self.x - margin <= x <= self.x + self.width + margin
            and self.y - margin <= y <= self.y + self.height + margin
        )

    def as_list(self) -> List[int]:
        return [self.x, self.y, self.width, self.height]


@dataclass(frozen=True)
class CrossDetectionSettings:
    search_window_pt: float
    template_margin_pt: float
    scales: Tuple[float, ...]
    min_score: float
    min_margin: float


@dataclass(frozen=True)
class LabelReaderSettings:
    atlas_path: Path
    advance_pt: float
    min_score: float
    min_margin: float


class BookletLayout:
    """Page geometry in one canonical frame: the odd-side page at a fixed DPI."""

    def __init__(self, data: Mapping[str, Any], base_dir: Path):
        try:
            self.layout_id = str(data["layout_id"])
            self.layout_version = str(data["layout_version"])
            page = data["page"]
            self.width_pt = float(page["width_pt"])
            self.height_pt = float(page["height_pt"])
            self.dpi = float(page["canonical_dpi"])
            crosses = data["crosses"]
            self.arm_length_pt = float(crosses["arm_length_pt"])
            self.stroke_pt = float(crosses["stroke_pt"])
            self.centre_square_pt = float(crosses["centre_square_pt"])
            self._cross_pt = {
                side: np.asarray(
                    [crosses[side][corner] for corner in CORNERS], dtype=np.float64
                )
                for side in SIDES
            }
            detection = crosses["detection"]
            self.cross_detection = CrossDetectionSettings(
                search_window_pt=float(detection["search_window_pt"]),
                template_margin_pt=float(detection["template_margin_pt"]),
                scales=tuple(float(scale) for scale in detection["scales"]),
                min_score=float(detection["min_score"]),
                min_margin=float(detection["min_margin"]),
            )
            header = data["header"]
            self._symbols = list(header["symbols"])
            self._labels = list(header["labels"])
            cover = data.get("cover") or {}
            self.cover_page = int(cover.get("page", 1))
            self._cover_symbols = list(cover.get("symbols") or [])
            reader = header["label_reader"]
            self.label_reader = LabelReaderSettings(
                atlas_path=base_dir / str(reader["atlas"]),
                advance_pt=float(reader["advance_pt"]),
                min_score=float(reader["min_score"]),
                min_margin=float(reader["min_margin"]),
            )
            self.tolerances = {
                str(name): float(value) for name, value in data["tolerances"].items()
            }
            self.templates = {
                str(code): int(template["page_count"])
                for code, template in data["templates"].items()
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise BookletLayoutError(
                "Booklet layout is incomplete: {}".format(exc)
            ) from exc
        if (
            any(self._cross_pt[side].shape != (4, 2) for side in SIDES)
            or min(self.width_pt, self.height_pt, self.dpi) <= 0
            or not self.cross_detection.scales
        ):
            raise BookletLayoutError("Booklet layout geometry is invalid")

    @property
    def version_tag(self) -> str:
        return "{}@{}".format(self.layout_id, self.layout_version)

    @property
    def px_per_pt(self) -> float:
        return self.dpi / 72.0

    @property
    def canonical_size_px(self) -> Tuple[int, int]:
        """Canonical (width, height) in pixels."""

        return (
            int(round(self.width_pt * self.px_per_pt)),
            int(round(self.height_pt * self.px_per_pt)),
        )

    def cross_centres_px(self, side: str = "odd") -> np.ndarray:
        """Nominal cross centres as canonical pixel indices, in ``CORNERS`` order."""

        # A point at p pt lies at p * scale from the page edge, which is half a
        # pixel past the centre of the pixel with that index.
        return self._cross_pt[side] * self.px_per_pt - 0.5

    @property
    def cross_aspect(self) -> float:
        """Height over width of the rectangle spanned by the crosses."""

        top_left, top_right, _, bottom_left = self._cross_pt["odd"]
        return float(
            np.linalg.norm(bottom_left - top_left)
            / np.linalg.norm(top_right - top_left)
        )

    @property
    def even_side_shift_pt(self) -> float:
        """How far even-side artwork sits to the left of odd-side artwork."""

        return float(
            self._cross_pt["odd"][:, 0].mean() - self._cross_pt["even"][:, 0].mean()
        )

    def symbol_regions(self) -> List[Tuple[Region, str]]:
        """Header code areas with the symbology each must contain."""

        return [
            (self._region(item["role"], item["rect_pt"]), str(item["symbology"]))
            for item in self._symbols
        ]

    def cover_symbol_regions(self) -> List[Tuple[Region, str]]:
        """Code areas printed on the cover in addition to the header."""

        return [
            (self._region(item["role"], item["rect_pt"]), str(item["symbology"]))
            for item in self._cover_symbols
        ]

    def label_regions(self) -> List[Tuple[Region, int]]:
        """Printed label areas with their expected digit counts."""

        return [
            (self._region(item["role"], item["rect_pt"]), int(item["digits"]))
            for item in self._labels
        ]

    def header_height_px(self) -> int:
        """Height of the canonical strip that contains every header element."""

        bottoms = [
            item["rect_pt"][1] + item["rect_pt"][3]
            for item in self._symbols + self._labels
        ]
        return int(np.ceil((max(bottoms) + 6.0) * self.px_per_pt))

    def _region(self, role: str, rect_pt: Sequence[float]) -> Region:
        x, y, width, height = (float(value) * self.px_per_pt for value in rect_pt)
        left, top = int(np.floor(x)), int(np.floor(y))
        return Region(
            role=str(role),
            x=left,
            y=top,
            width=int(np.ceil(x + width)) - left,
            height=int(np.ceil(y + height)) - top,
        )


def load_booklet_layout(source: Union[None, str, Path] = None) -> BookletLayout:
    """Load the default layout or a layout file."""

    path = Path(source) if source is not None else DEFAULT_LAYOUT_PATH
    try:
        data: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BookletLayoutError(
            "Could not read booklet layout '{}': {}".format(path, exc)
        ) from exc
    return BookletLayout(data, path.parent)
