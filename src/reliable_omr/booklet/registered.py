"""Integrity boundary for offline geometry checks; not part of the HTTP response."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from .contracts import BookletPageRead, PageReadStatus
from .geometry import GeometryValidationError
from .layout import CORNERS, load_booklet_layout
from .registration import Registration


def fingerprint(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array))).hexdigest()


def _seal(source, read, raster):
    payload = json.dumps(
        [source, read.to_dict(), raster], sort_keys=True, allow_nan=False
    )
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class RegisteredPage:
    source_sha256: str
    read: BookletPageRead
    canonical: np.ndarray | None
    canonical_sha256: str | None
    seal: str

    @classmethod
    def _capture(cls, source, read, canonical):
        src = fingerprint(source)
        if canonical is not None:
            canonical.setflags(write=False)
        dst = fingerprint(canonical) if canonical is not None else None
        return cls(src, read, canonical, dst, _seal(src, read, dst))

    def verify(self, artifact, issuance):
        """Select by decoded serial/page, never by source index or image dimensions."""
        read = self.read
        identity = read.identity
        reg = read.registration
        layout = load_booklet_layout()
        if (
            read.status != PageReadStatus.READ
            or identity is None
            or self.canonical is None
        ):
            raise GeometryValidationError("No trusted registered page")
        if (
            self.canonical.shape != artifact.page_size_px[::-1]
            or self.canonical.dtype != np.uint8
            or reg.canonical_size_px != list(artifact.page_size_px)
            or self.canonical_sha256 != fingerprint(self.canonical)
            or self.seal != _seal(self.source_sha256, read, self.canonical_sha256)
        ):
            raise GeometryValidationError("Swapped raster or registration diagnostics")
        number = identity.page_number
        expected = [p for p in issuance["pages"] if p["pageNumber"] == number]
        if (
            issuance.get("testOnly") is not True
            or issuance.get("status") != "issued"
            or issuance.get("bookletSerial") != identity.booklet_serial
            or issuance.get("templateCode") != artifact.template_id
            or issuance.get("expectedPageCount") != artifact.layout["page"]["pageCount"]
            or issuance.get("geometryRevision") != artifact.revision
            or issuance.get("geometryDigest") != artifact.layout["geometryDigest"]
            or issuance.get("artworkRevision") != artifact.layout["artworkRevision"]
            or issuance.get("registrationRevision") != read.layout_version
            or read.layout_version != layout.version_tag
            or len(expected) != 1
            or expected[0].get("role") != artifact.page_role(number)
            or read.side != ("odd" if number % 2 else "even")
            or reg.physical_side_hint not in (None, read.side)
            or identity.page_token != expected[0]["pageToken"]
            or {l.role: l.text for l in read.labels if l.read}
            != {
                "page_label": expected[0]["pageLabel"],
                "booklet_label": identity.booklet_serial,
            }
            or {s.role: s.text for s in read.symbols if s.decoded}
            != {
                "page_qr": expected[0]["pageQrPayload"],
                "page_token": identity.page_token,
                "booklet_qr": issuance["bookletQrPayload"],
            }
            or [s.text for s in read.extra_symbols if s.decoded]
            != ([issuance["bookletQrPayload"]] if number == 1 else [])
        ):
            raise GeometryValidationError(
                "Identity, issuance, side, role or revision mismatch"
            )
        transform = np.asarray(reg.transform, dtype=float)
        if (
            reg.method != "four_cross_homography"
            or reg.rotation_degrees not in (0, 90, 180, 270)
            or transform.shape != (3, 3)
            or not np.isfinite(transform).all()
            or np.linalg.matrix_rank(transform) != 3
            or set(reg.cross_centres_px) != set(CORNERS)
        ):
            raise GeometryValidationError("Invalid registration transform")
        points = np.array([reg.cross_centres_px[c] for c in CORNERS])
        if (
            points.shape != (4, 2)
            or len(np.unique(points, axis=0)) != 4
            or not np.isfinite(points).all()
            or (points < 0).any()
            or (points >= reg.source_size_px).any()
        ):
            raise GeometryValidationError("Invalid registration crosses")
        ordered = np.roll(points, -reg.rotation_degrees // 90, axis=0)
        warped = Registration(reg.rotation_degrees, transform).to_canonical(ordered)
        residual = float(
            np.linalg.norm(warped - layout.cross_centres_px(), axis=1).max()
        )
        # The reader serializes the homography to eight decimals and centres to two.
        if (
            not np.isfinite(residual)
            or residual > layout.tolerances["landmark_error_pt"] * layout.px_per_pt
        ):
            raise GeometryValidationError("Cross reprojection exceeds reader tolerance")
        return residual
