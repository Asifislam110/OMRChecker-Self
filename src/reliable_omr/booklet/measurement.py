"""Synthetic-only sampling of verified reader frames. No service entry point."""

import base64
import hashlib
import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..sampling import Sample, normalized_window
from .fields import Calibration, PageObservations, _observe_fields
from .geometry import DEFAULT_GEOMETRY_PATH, REVISIONS, GeometryValidationError, load_geometry
from .registered import RegisteredPage

PROFILE = "osm-digital-measurement@1"
GEOMETRY_SHA = "04afbf5fe794ba5e4d00d33a4294893e9a528b25829ea177089b54ae9b48efd2"
# Exact TEST_ONLY first prints. Never use the measured page to construct a stencil.
BLANKS = {
    "BISE-SGD-MATRIC-MATH-34": ("000920101", "83e7d71e3f875b0eff9629d1cbfdf84381059d81ae31da4fea3355fa03552357"),
    "BISE-SGD-MATRIC-SCIENCE-26": ("000920201", "bfaeaf6c7ce9fcc6358f990d724f152e9611f9b9c9704107bcc7c5eecb2f2aa4"),
}
PACKS = {
    "BISE-SGD-MATRIC-MATH-34": "930cba0a04ac9cf0be6df48cc0884fccfc398affb996f570fe180783bda2b790",
    "BISE-SGD-MATRIC-SCIENCE-26": "57ec8adfd09d7299c020a6a64ab1729c418a37c3183bea03aad8535dd920d027",
}
MASK_DIR = Path(__file__).with_name("layouts") / "digital-v1"


def binding(art):
    page = art.layout["page"]
    return dict(profile=PROFILE, template=art.template_id, revision=art.revision,
                geometry=art.layout["geometryDigest"], geometryFile=GEOMETRY_SHA,
                artwork=art.layout["artworkSha256"], artworkRevision=art.layout["artworkRevision"],
                blankPdf=BLANKS[art.template_id][1], frame=art.layout["registrationRevision"],
                coordinates=page["coordinateConvention"], dpi=page["canonicalDpi"],
                size=list(art.page_size_px), pixelCenterOffset=-0.5)


def windows(art, template):
    """Apply geometry bands and reject shared pixels, including background."""
    occupied = np.zeros(template.size_px[::-1], bool)
    scale = art.layout["page"]["canonicalDpi"] / 144
    for field, row in zip(template.fields, art.page_fields(template.page_number), strict=True):
        for opt, raw in zip(field.options, row["options"], strict=True):
            m = raw["measurement"]
            bands = tuple(m[k] for k in ("inner", "ringInner", "ringOuter",
                                         "backgroundInner", "backgroundOuter"))
            axes = (raw["widthPt"] * scale, raw["heightPt"] * scale)
            w = normalized_window(template.size_px, opt.center_px, axes, bands)
            if np.any(occupied[w.roi] & w.footprint):
                raise ValueError("overlapping_measurement_regions")
            occupied[w.roi] |= w.footprint
            yield (field.field_id, opt.label), w, bands


def smoke_profile(template, bands):
    # Identical diagnostic thresholds to the Phase 2B smoke run.
    return Calibration(template.layout_version, template.revision, "SYNTHETIC_ONLY",
                       *bands, 0.09, 0.4, 0.55, 0.1, 180, 1, 0.15, 250)


def _samples(art, template, payload):
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("missing_measurement_mask")
    if hashlib.sha256(payload).hexdigest() != PACKS[art.template_id]:
        raise ValueError("mask_digest_mismatch")
    pack = json.loads(zlib.decompress(payload))
    if pack["binding"] != binding(art):
        raise ValueError("incompatible_measurement_mask")
    masks = pack["pages"].get(str(template.page_number))
    if not masks:
        raise ValueError("missing_measurement_mask")
    samples = {}
    profile = None
    for key, w, bands in windows(art, template):
        if not profile:
            profile = smoke_profile(template, bands)
        elif profile != smoke_profile(template, bands):
            raise ValueError("incompatible_measurement_mask")
        entry = masks.get(key[0], {}).get(key[1])
        if not entry:
            raise ValueError("missing_measurement_mask")
        indices, values = (np.frombuffer(base64.b64decode(s, validate=True), np.uint8)
                           for s in entry)
        excluded = np.unpackbits(indices, count=w.interior.size).reshape(w.interior.shape).astype(bool)
        if np.any(excluded & ~w.interior) or excluded.sum() != values.size or not values.size:
            raise ValueError("incompatible_measurement_mask")
        samples[key] = Sample(w, excluded, values)
    if len(samples) != sum(map(len, masks.values())):
        raise ValueError("incompatible_measurement_mask")
    return samples, profile


@dataclass(frozen=True)
class Measurement:
    holds: tuple[str, ...]
    page: PageObservations | None = None
    evidence: dict | None = None


def _check_evidence(stats):
    if stats["usablePx"] < 128 or stats["usablePct"] < 30 or stats["backgroundPx"] < 64:
        return "insufficient_usable_pixels"
    if stats["backgroundInkPx"] or stats["backgroundMedian"] < 200:
        return "contaminated_background"
    if not stats["ringDarkPx"]:
        return "insufficient_outline_contrast"
    if stats["protectedDarkenedPx"] and not stats["innerInkPx"]:
        return "protected_ink_uncertain"
    return None


def measure_registered(frame, issued, mask_bytes, *, geometry_path=DEFAULT_GEOMETRY_PATH):
    """Explicit test-only opt-in. Missing evidence never falls back to a circular disk."""
    if not isinstance(issued, dict) or issued.get("templateCode") not in REVISIONS:
        return Measurement(("template_unavailable",))
    code = issued["templateCode"]
    if not issued.get("geometryDigest") or not geometry_path:
        return Measurement(("missing_geometry",))
    if issued.get("geometryRevision") != REVISIONS[code][0]:
        return Measurement(("unknown_layout_revision",))
    try:
        art = load_geometry(code, geometry_path, issued["geometryRevision"])
    except (GeometryValidationError, OSError):
        return Measurement(("missing_geometry" if not Path(geometry_path).is_file()
                            else "invalid_geometry",))
    if (hashlib.sha256(art._source).hexdigest() != GEOMETRY_SHA
            or issued["geometryDigest"] != art.layout["geometryDigest"]):
        return Measurement(("geometry_digest_mismatch",))
    if issued.get("artworkRevision") != art.layout["artworkRevision"]:
        return Measurement(("template_artwork_mismatch",))
    if not isinstance(frame, RegisteredPage):
        return Measurement(("invalid_registration",))
    try:
        residual = frame.verify(art, issued)
        if residual > 0.5:
            return Measurement(("registration_landmark_mismatch",))
    except (ValueError, KeyError, AttributeError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
        reasons = tuple(r.code for r in getattr(frame.read, "reasons", ()))
        if "reprojection" in str(exc):
            return Measurement(("registration_landmark_mismatch",))
        return Measurement(("invalid_registration", *reasons))
    n = frame.read.identity.page_number
    if not art.page_fields(n):
        return Measurement(("no_field_geometry",))
    template = art.to_page_template(n)
    try:
        samples, profile = _samples(art, template, mask_bytes)
        stats = {key: s.evidence(frame.canonical) for key, s in samples.items()}
        invalid = {key: reason for key, e in stats.items() if (reason := _check_evidence(e))}
        page = _observe_fields(frame.canonical, frame.read, template, profile, samples, invalid)
    except ValueError as exc:
        return Measurement((str(exc),))
    return Measurement(tuple(i.code for i in page.quality.issues), page, stats)


