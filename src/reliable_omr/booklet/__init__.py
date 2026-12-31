"""Answer-booklet page identity for on-screen marking.

Separate from the school A4 OMR workflow: it registers pages by their four
plus-crosses and reads the three header codes and printed labels.
"""

from src.reliable_omr.booklet.contracts import BookletPageRead, PageReadStatus
from src.reliable_omr.booklet.layout import BookletLayout, load_booklet_layout
from src.reliable_omr.booklet.reader import BookletPageReader
from src.reliable_omr.booklet.geometry import (
    GeometryArtifact,
    GeometryValidationError,
    load_geometry,
    point_to_pixels,
    validate_geometry_file,
)

__all__ = [
    "BookletLayout",
    "BookletPageRead",
    "BookletPageReader",
    "PageReadStatus",
    "load_booklet_layout",
    "GeometryArtifact",
    "GeometryValidationError",
    "load_geometry",
    "point_to_pixels",
    "validate_geometry_file",
]
