"""Shared data types for the multi-stage visual-understanding system.

Conventions
-----------
* All bounding boxes are in **pixel coordinates of the ORIGINAL (reference) image**.
  A box is never invented: evidence regions come only from a detector, a grounding
  model or boxes a model actually returned (``source`` records which).
* Every model response carries ``simulated`` / ``remote`` flags so that test doubles can
  never be mistaken for real inference downstream (UI, exports, evaluation).
* Scores are *uncalibrated evidence strengths*, not probabilities, unless a calibrator
  has been fitted (see ``src/model_router.py::ConfidenceCalibrator``).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field, fields as dataclass_fields
from numbers import Real
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from PIL import ImageOps


TARGET_OPERATION_V2_FIELDS = (
    "operation_schema_version", "namespace", "condition_id", "operation_type", "run_uuid",
    "claim_id", "assertion_key", "subject_dependency", "object_dependency", "policy_version",
    "prompt_sha256", "model_id", "provider", "model_family", "image_sha256",
)
ORIGINAL_IMAGE_IDENTITY_SCHEMA = "tavci-original-image-identity-v1"
ORIGINAL_IMAGE_COLOR_REPRESENTATION = "RGB"
INFERENCE_IMAGE_PREPROCESSING_POLICY = "pillow-exif-transpose-to-rgb-v1"
_ORIGINAL_IMAGE_IDENTITY_DOMAIN = b"TAVCI\x00ORIGINAL-IMAGE-IDENTITY\x00"
_ORIGINAL_IMAGE_CONTEXT_DOMAIN = b"TAVCI\x00ORIGINAL-IMAGE-EVIDENCE-CONTEXT\x00v2\x00"
TARGET_OPERATION_V3_FIELDS = TARGET_OPERATION_V2_FIELDS + (
    "original_image_identity_schema", "original_image_identity_sha256",
    "image_width", "image_height", "image_color_representation",
    "original_image_context_id",
)
_ORIGINAL_CONTEXT_ISSUER = object()


def target_operation_sha256(operation: Mapping[str, Any]) -> str:
    """Hash a complete versioned target-operation identity, including explicit nulls.

    Schema v2 retains its exact historical serialization. Schema v3 is domain
    separated and binds the dimension-aware original-image identity and context ID.
    """
    version = operation.get("operation_schema_version")
    if version == 2 and type(version) is int:
        fields = TARGET_OPERATION_V2_FIELDS
        domain = b""
        ensure_ascii = True  # preserve the exact v2 byte representation
    elif version == 3 and type(version) is int:
        fields = TARGET_OPERATION_V3_FIELDS
        domain = b"TAVCI\x00TARGET-OPERATION\x00v3\x00"
        ensure_ascii = False
    else:
        raise ValueError("unsupported target-operation schema version")
    if any(field not in operation for field in fields):
        raise ValueError(f"target operation is missing a canonical v{version} hash field")
    payload = {field: operation[field] for field in fields}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=ensure_ascii).encode("utf-8")
    return hashlib.sha256(domain + encoded).hexdigest()


@dataclass(frozen=True)
class CanonicalOriginalImageIdentity:
    """Deterministic identity for a decoded, canonical 8-bit RGB image."""
    schema: str
    sha256: str
    pixel_sha256: str
    width: int
    height: int
    color_representation: str

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": self.schema, "sha256": self.sha256,
                "pixel_sha256": self.pixel_sha256, "width": self.width,
                "height": self.height, "color_representation": self.color_representation}


def original_image_identity_sha256_from_parts(pixel_sha256: str, width: int, height: int,
                                               color_representation: str = ORIGINAL_IMAGE_COLOR_REPRESENTATION,
                                               schema: str = ORIGINAL_IMAGE_IDENTITY_SCHEMA) -> str:
    """Hash canonical image identity fields using strict JSON and domain separation.

    The legacy pixel-only digest remains SHA-256 over interleaved RGB pixel bytes.
    This separate digest hashes a deterministic JSON object containing that digest,
    exact integer dimensions, the color representation, and the versioned schema.
    """
    if (not isinstance(pixel_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", pixel_sha256)
            or type(width) is not int or type(height) is not int or width <= 0 or height <= 0
            or color_representation != ORIGINAL_IMAGE_COLOR_REPRESENTATION
            or schema != ORIGINAL_IMAGE_IDENTITY_SCHEMA):
        raise ValueError("invalid canonical original-image identity fields")
    payload = {"color_representation": color_representation, "height": height,
               "pixel_sha256": pixel_sha256, "schema": schema, "width": width}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(_ORIGINAL_IMAGE_IDENTITY_DOMAIN + encoded).hexdigest()


def canonical_original_image_identity(image: Any) -> CanonicalOriginalImageIdentity:
    """Derive pixel-only and complete identities from the decoded image itself."""
    rgb = image.convert("RGB")
    if getattr(rgb, "mode", None) != ORIGINAL_IMAGE_COLOR_REPRESENTATION:
        raise ValueError("canonical image conversion did not produce RGB")
    width, height = rgb.size
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("canonical image has invalid dimensions")
    pixel_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
    identity_sha = original_image_identity_sha256_from_parts(pixel_sha, width, height)
    return CanonicalOriginalImageIdentity(ORIGINAL_IMAGE_IDENTITY_SCHEMA, identity_sha,
                                          pixel_sha, width, height,
                                          ORIGINAL_IMAGE_COLOR_REPRESENTATION)


def prepare_inference_image_rgb(image: Any) -> Any:
    """Apply the exact orientation and RGB conversion used before inference.

    Pillow's EXIF orientation is applied before RGB decoding so dimensions,
    pixel hashes, and image identity all describe the pixels actually passed to
    the model. The returned image has no unresolved orientation metadata.
    """
    oriented = ImageOps.exif_transpose(image)
    rgb = oriented.convert(ORIGINAL_IMAGE_COLOR_REPRESENTATION)
    if getattr(rgb, "mode", None) != ORIGINAL_IMAGE_COLOR_REPRESENTATION:
        raise ValueError("inference image preprocessing did not produce RGB")
    width, height = rgb.size
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("inference image preprocessing produced invalid dimensions")
    return rgb


def canonical_inference_image_identity(image: Any) -> CanonicalOriginalImageIdentity:
    """Identify the EXIF-oriented RGB representation used by the runner."""
    return canonical_original_image_identity(prepare_inference_image_rgb(image))


def original_image_context_sha256(*, image_rgb_sha256: str, identity_sha256: str,
                                  identity_schema: str, width: int, height: int,
                                  color_representation: str, view_id: str,
                                  detections: Sequence[Mapping[str, Any]]) -> str:
    """Fingerprint complete image identity and normalized trusted detections."""
    detection_rows = [{"label": row["label"], "normalized_label": row["normalized_label"],
                       "detection_id": row["detection_id"], "region_id": row["region_id"],
                       "box": list(row["box"]), "entity_id": row["entity_id"],
                       "source": row["source"], "simulated": row["simulated"]}
                      for row in detections]
    detection_rows.sort(key=lambda row: (row["detection_id"], row["region_id"],
                                         row["entity_id"], row["source"]))
    payload = {"image_rgb_sha256": image_rgb_sha256,
               "original_image_identity_sha256": identity_sha256,
               "original_image_identity_schema": identity_schema,
               "image_width": width, "image_height": height,
               "image_color_representation": color_representation,
               "view_id": view_id, "detections": detection_rows}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(_ORIGINAL_IMAGE_CONTEXT_DOMAIN + encoded).hexdigest()

# --------------------------------------------------------------------------- #
# Verification statuses
# --------------------------------------------------------------------------- #
SUPPORTED = "supported"
PARTIAL = "partial"
UNCERTAIN = "uncertain"
UNSUPPORTED = "unsupported"
STATUSES = (SUPPORTED, PARTIAL, UNCERTAIN, UNSUPPORTED)

# Claim kinds
K_OBJECT, K_ATTRIBUTE, K_ACTION, K_RELATION = "object", "attribute", "action", "relation"
K_SCENE, K_TEXT, K_COUNT = "scene", "text", "count"


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BBox:
    """Axis-aligned box ``(x0, y0, x1, y1)`` in original-image pixels (x1/y1 exclusive)."""
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def clamp(self, w: int, h: int) -> "BBox":
        return BBox(min(max(self.x0, 0.0), w), min(max(self.y0, 0.0), h),
                    min(max(self.x1, 0.0), w), min(max(self.y1, 0.0), h))

    def valid(self, min_side: float = 2.0) -> bool:
        return self.width >= min_side and self.height >= min_side

    def iou(self, other: "BBox") -> float:
        ix0, iy0 = max(self.x0, other.x0), max(self.y0, other.y0)
        ix1, iy1 = min(self.x1, other.x1), min(self.y1, other.y1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def intersection_over_self(self, other: "BBox") -> float:
        """Fraction of *this* box covered by ``other`` (containment test)."""
        ix0, iy0 = max(self.x0, other.x0), max(self.y0, other.y0)
        ix1, iy1 = min(self.x1, other.x1), min(self.y1, other.y1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        return inter / self.area if self.area > 0 else 0.0

    def union(self, other: "BBox") -> "BBox":
        return BBox(min(self.x0, other.x0), min(self.y0, other.y0),
                    max(self.x1, other.x1), max(self.y1, other.y1))

    def expand(self, frac: float, w: int, h: int) -> "BBox":
        """Grow by ``frac`` of each side (context margin), clamped to the image."""
        dx, dy = self.width * frac, self.height * frac
        return BBox(self.x0 - dx, self.y0 - dy, self.x1 + dx, self.y1 + dy).clamp(w, h)

    def to_list(self) -> List[float]:
        return [round(self.x0, 1), round(self.y0, 1), round(self.x1, 1), round(self.y1, 1)]

    @classmethod
    def from_norm(cls, x0: float, y0: float, x1: float, y1: float, w: int, h: int,
                  scale: float = 1.0) -> "BBox":
        """Build from normalised coordinates (``scale`` = 1.0 for [0,1], 1000 for [0,1000])."""
        b = cls(x0 / scale * w, y0 / scale * h, x1 / scale * w, y1 / scale * h)
        return BBox(min(b.x0, b.x1), min(b.y0, b.y1), max(b.x0, b.x1), max(b.y0, b.y1)).clamp(w, h)


def bbox_geometry_error(coords: Any, image_width: int, image_height: int) -> Optional[str]:
    """Return a stable error code for malformed/out-of-image ``(x0,y0,x1,y1)``.

    Coordinates are pixel edges with left/top inclusive and right/bottom exclusive;
    a box may touch x==width or y==height. Positive area is required, with no
    additional minimum-pixel threshold. Invalid boxes are never clipped here.
    """
    if (type(image_width) is not int or type(image_height) is not int
            or image_width <= 0 or image_height <= 0):
        return "invalid_image_dimensions"
    if not isinstance(coords, (tuple, list)) or len(coords) != 4:
        return "invalid_coordinate_count"
    if any(not isinstance(value, Real) or isinstance(value, bool) for value in coords):
        return "invalid_coordinate_type"
    try:
        values = tuple(float(value) for value in coords)
    except (OverflowError, TypeError, ValueError):
        return "non_finite_coordinate"
    if any(not math.isfinite(value) for value in values):
        return "non_finite_coordinate"
    x0, y0, x1, y1 = values
    if x1 <= x0:
        return "non_positive_width"
    if y1 <= y0:
        return "non_positive_height"
    if x0 < 0 or y0 < 0:
        return "negative_coordinate"
    if x1 > image_width:
        return "exceeds_image_width"
    if y1 > image_height:
        return "exceeds_image_height"
    return None


def normalize_detection_label(label: str) -> str:
    """Canonical label form used for detection identity and context comparison."""
    return " ".join(re.sub(r"[^\w]+", " ", str(label).casefold(), flags=re.UNICODE).split())


def detection_geometry_error(box: Any, image_width: int, image_height: int) -> Optional[str]:
    """Apply the geometry policy to both detector coordinates and serialized form."""
    if not isinstance(box, BBox):
        return "invalid_coordinate_type"
    raw = (box.x0, box.y0, box.x1, box.y1)
    problem = bbox_geometry_error(raw, image_width, image_height)
    if problem:
        return problem
    try:
        serialized = box.to_list()
    except (TypeError, ValueError, OverflowError):
        return "invalid_coordinate_type"
    return bbox_geometry_error(serialized, image_width, image_height)


# --------------------------------------------------------------------------- #
# Model responses and detections
# --------------------------------------------------------------------------- #
@dataclass
class VLMResponse:
    text: str
    model_id: str
    provider: str
    latency_ms: float = 0.0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cost_usd: Optional[float] = None      # None = unknown (local models, or no price configured)
    simulated: bool = False               # True ONLY for test doubles
    remote: bool = False                  # True when the image left this machine
    family: str = ""                      # model family, used for evidence independence

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Detection:
    label: str
    box: BBox
    score: Optional[float] = None         # detector confidence: UNCALIBRATED
    source: str = ""                      # e.g. "owlv2", "florence2", "vlm-grounding"
    simulated: bool = False
    family: str = ""
    entity_id: str = ""                # optional instance identity for unambiguous claim-region association

    @property
    def region_id(self) -> str:
        """Stable identifier for the observed box, not a claim that boxes are entities.

        Equal pixel-coordinate boxes share a region ID even when detector vocabulary
        passes returned different labels. Entity identity remains a separate,
        upstream-provided field and is never synthesized here.
        """
        coords = [round(value, 1) for value in self.box.to_list()]
        payload = json.dumps(coords, separators=(",", ":"))
        return "region:" + hashlib.sha256(payload.encode("ascii")).hexdigest()[:24]

    @property
    def detection_id(self) -> str:
        """Stable record identifier for a normalized label and observed box."""
        normalized_label = normalize_detection_label(self.label)
        payload = json.dumps({"label": normalized_label, "region_id": self.region_id},
                             ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return "detection:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def to_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "box": self.box.to_list(), "score": self.score,
                "source": self.source, "simulated": self.simulated, "entity_id": self.entity_id,
                "detection_id": self.detection_id, "region_id": self.region_id}


@dataclass(frozen=True)
class OriginalImageDetectionRecord:
    """Immutable canonical detector record owned by the in-process pipeline."""
    label: str
    normalized_label: str
    detection_id: str
    region_id: str
    box: Tuple[float, float, float, float]
    entity_id: str
    source: str
    simulated: bool
    view_id: str = "original"


@dataclass(frozen=True)
class OriginalImageEvidenceContext:
    """Typed snapshot of detector records bound to a decoded original RGB image.

    This is an in-process provenance boundary, not a cryptographic signature.
    The factory derives both legacy pixel-only and canonical dimension-aware image
    identities from the actual PIL image. The context fingerprint includes the full
    identity and detector records; the expanded-output builder rechecks it and binds
    it to the target operation, result evidence, and row.
    """
    image_rgb_sha256: str
    original_image_identity_sha256: str
    original_image_identity_schema: str
    image_width: int
    image_height: int
    image_color_representation: str
    detections: Tuple[OriginalImageDetectionRecord, ...]
    view_id: str
    context_id: str
    _issuer_token: Any = field(default=None, repr=False, compare=False)

    @classmethod
    def from_image(cls, image: Any, detections: Sequence[Detection], *,
                   view_id: str = "original") -> "OriginalImageEvidenceContext":
        if view_id != "original":
            raise ValueError("original image evidence context requires view_id='original'")
        rgb = image.convert("RGB")
        identity = canonical_original_image_identity(rgb)
        width, height = identity.width, identity.height
        pixel_hash = identity.pixel_sha256
        records = []
        for detection in detections:
            if not isinstance(detection, Detection):
                raise TypeError("original detector context entries must be Detection records")
            # Preserve the existing serialized coordinate scalar form because the
            # stable region hash is over JSON numbers (integer 10 vs float 10.0).
            geometry_problem = detection_geometry_error(detection.box, width, height)
            if geometry_problem:
                raise ValueError(f"invalid original-image detection geometry: {geometry_problem}")
            box = tuple(detection.box.to_list())
            records.append(OriginalImageDetectionRecord(
                label=detection.label,
                normalized_label=normalize_detection_label(detection.label),
                detection_id=detection.detection_id,
                region_id=detection.region_id,
                box=box,
                entity_id=detection.entity_id or "",
                source=detection.source or "",
                simulated=detection.simulated is True,
                view_id="original",
            ))
        # Repeated detector queries for the same exact record are one observation;
        # records that conflict are retained so downstream validation fails closed.
        unique = {}
        for record in records:
            key = (record.detection_id, record.region_id, record.normalized_label,
                   record.box, record.entity_id, record.simulated)
            unique.setdefault(key, record)
        stable_records = tuple(sorted(unique.values(), key=lambda item: (
            item.detection_id, item.region_id, item.entity_id, item.source)))
        serialized_records = [{"label": row.label, "normalized_label": row.normalized_label,
                               "detection_id": row.detection_id, "region_id": row.region_id,
                               "box": list(row.box), "entity_id": row.entity_id,
                               "source": row.source, "simulated": row.simulated}
                              for row in stable_records]
        context_id = original_image_context_sha256(
            image_rgb_sha256=pixel_hash, identity_sha256=identity.sha256,
            identity_schema=identity.schema, width=width, height=height,
            color_representation=identity.color_representation, view_id="original",
            detections=serialized_records)
        return cls(pixel_hash, identity.sha256, identity.schema, width, height,
                   identity.color_representation, stable_records, "original", context_id,
                   _ORIGINAL_CONTEXT_ISSUER)

    def target_identity_snapshot(self) -> Dict[str, Any]:
        """Serializable target/result identity fields, including the detector context."""
        return {"image_sha256": self.image_rgb_sha256,
                "original_image_identity_schema": self.original_image_identity_schema,
                "original_image_identity_sha256": self.original_image_identity_sha256,
                "image_width": self.image_width, "image_height": self.image_height,
                "image_color_representation": self.image_color_representation,
                "original_image_context_id": self.context_id}


# --------------------------------------------------------------------------- #
# Claims, evidence, verdicts
# --------------------------------------------------------------------------- #
@dataclass
class Claim:
    id: str
    text: str                             # atomic natural-language claim
    kind: str                             # K_* constant
    subject: str = ""                     # head noun of the subject ("dog")
    value: str = ""                       # the asserted value (colour, action, object, relation, string...)
    object: str = ""                      # second argument of relations ("ball")
    importance: str = "medium"            # high | medium | low
    source_caption: str = ""              # which caption this claim was extracted from
    candidate: str = "original"           # enhancement candidate whose caption produced it
    polarity: int = 1                      # +1 asserted, -1 negated; not a confidence score
    qualifiers: Tuple[str, ...] = ()       # visible qualifiers that change assertion identity
    entity_id: str = ""                    # optional cross-view subject instance link from grounding/alignment
    object_entity_id: str = ""              # optional explicit identity for a relation/transitive-action object endpoint
    property_name: str = ""                # e.g. color, shape, horizontal_position; inferred if absent
    transformation_id: str = ""            # operation that produced this source view, if any
    transformation_provenance: Dict[str, Any] = field(default_factory=dict)
    view_id: str = ""                       # exact global/crop view that generated this occurrence
    source_type: str = "global_candidate_caption"  # global_candidate_caption | supplemental_region_caption
    source_image_hash: str = ""             # SHA-256 of the RGB pixels supplied to the caption call
    source_model: str = ""                   # model identifier that generated source_caption
    crop_coordinates: Optional[List[float]] = None  # crop box in original-image pixel coordinates
    # Additive development-extraction provenance. These fields stay outside
    # exact assertion identity except for entity_type and quantifier, which
    # materially constrain the proposition. Historical claims keep v2 IDs.
    source_caption_id: str = ""
    source_quote: str = ""
    source_span_start: Optional[int] = None
    source_span_end: Optional[int] = None
    entity_type: str = ""
    quantifier: str = ""
    ambiguity_status: str = "none"

    @staticmethod
    def _canonical_part(value: str) -> str:
        value = re.sub(r"[^\w]+", " ", value.casefold(), flags=re.UNICODE)
        return " ".join(value.split())

    @property
    def canonical_representation(self) -> str:
        """Exact assertion content, deliberately excluding its source view."""
        data = {
            "kind": self._canonical_part(self.kind),
            "subject": self._canonical_part(self.subject),
            "property": self._canonical_part(self.property_name),
            "value": self._canonical_part(self.value),
            "object": self._canonical_part(self.object),
            "entity_id": self._canonical_part(self.entity_id),
            "polarity": 1 if self.polarity >= 0 else -1,
            "qualifiers": sorted(self._canonical_part(q) for q in self.qualifiers),
        }
        # Preserve every v1 key when no object-endpoint identity is present. The
        # optional v2 field participates only when explicitly supplied.
        if self.object_entity_id:
            data["object_entity_id"] = self._canonical_part(self.object_entity_id)
        if self.entity_type:
            data["entity_type"] = self._canonical_part(self.entity_type)
        if self.quantifier:
            data["quantifier"] = self._canonical_part(self.quantifier)
        return json.dumps(data, sort_keys=True, separators=(",", ":"))

    @property
    def assertion_key(self) -> str:
        """Stable exact-assertion key used for verdict association across views."""
        return hashlib.sha256(self.canonical_representation.encode("utf-8")).hexdigest()

    @property
    def record_id(self) -> str:
        """Unique serialization key for this occurrence of an assertion."""
        view = self._canonical_part(self.candidate or "original")
        local = self._canonical_part(self.id)
        return f"{view}:{local}:{self.assertion_key[:12]}"

    def to_dict(self) -> Dict[str, Any]:
        development_fields = (self.source_caption_id, self.source_quote, self.source_span_start,
                              self.source_span_end, self.entity_type, self.quantifier,
                              self.ambiguity_status != "none")
        schema_version = 3 if any(development_fields) else 2
        return {**asdict(self), "claim_schema_version": schema_version,
                "canonical_representation": self.canonical_representation,
                "assertion_key": self.assertion_key, "record_id": self.record_id}

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "Claim":
        """Load v1 historical claims or additive v2 endpoint identities.

        A missing version is treated as v1. Legacy rows retain their original
        assertion keys because an empty object_entity_id is excluded from v1
        canonicalization.
        """
        version = row.get("claim_schema_version", 1)
        if type(version) is not int or version not in (1, 2, 3):
            raise ValueError(f"unsupported claim_schema_version: {version!r}")
        if version == 1 and row.get("object_entity_id") not in (None, ""):
            raise ValueError("claim_schema_version 1 cannot carry object_entity_id")
        if version == 3:
            if any(not isinstance(row.get(key), str) for key in
                   ("source_caption_id", "source_quote", "entity_type", "quantifier", "ambiguity_status")):
                raise ValueError("claim_schema_version 3 requires string extraction provenance fields")
            start, end = row.get("source_span_start"), row.get("source_span_end")
            if (type(start) is not int or type(end) is not int or start < 0 or end <= start
                    or end > len(row.get("source_caption", ""))
                    or row["source_caption"][start:end] != row["source_quote"]):
                raise ValueError("claim_schema_version 3 source span must identify its exact quote")
        allowed = {item.name for item in dataclass_fields(cls)}
        values = {key: value for key, value in row.items() if key in allowed}
        values.setdefault("object_entity_id", "")
        if isinstance(values.get("qualifiers"), list):
            values["qualifiers"] = tuple(values["qualifiers"])
        return cls(**values)


@dataclass
class Evidence:
    """One observation bearing on a claim."""
    family: str                           # independence family: "vlm:<family>", "detector", "clip", "ocr", "geometry", "pixel"
    kind: str                             # human-readable: detector | vlm_region_probe | vlm_global_probe | clip | ocr | geometry | pixel_stats | generator_self
    direction: int                        # +1 supports, -1 contradicts, 0 neutral
    strength: float                       # prior strength in [0, 1] (NOT a probability)
    detail: str                           # what was observed, in words
    model_id: str = ""
    region: Optional[BBox] = None         # only if a real region produced the evidence
    independent: bool = True              # False when the generating model also produced this evidence
    view: str = "original"                # image view the evidence came from
    simulated: bool = False
    provenance_id: str = ""               # operation identity when evidence belongs to a target inspection
    original_image_identity: Optional[Dict[str, Any]] = None  # present on schema-v3 target evidence only

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["region"] = self.region.to_list() if self.region else None
        if self.original_image_identity is None:
            d.pop("original_image_identity", None)
        if not self.provenance_id:
            d.pop("provenance_id", None)
        return d


@dataclass
class ClaimVerdict:
    claim: Claim
    status: str                           # one of STATUSES
    verified: bool                        # False = no independent check was performed
    support: float                        # combined independent support in [0,1] (uncalibrated)
    contradiction: float                  # combined independent contradiction in [0,1] (uncalibrated)
    evidence: List[Evidence] = field(default_factory=list)
    rationale: str = ""
    broadened_to: Optional[str] = None    # safer, broader wording when the specific claim failed
    subject_dependency: Dict[str, Any] = field(default_factory=dict)
    object_dependency: Optional[Dict[str, Any]] = None
    original_image_identity: Optional[Dict[str, Any]] = None

    def regions(self) -> List[BBox]:
        return [e.region for e in self.evidence if e.region is not None and e.direction > 0]

    def to_dict(self) -> Dict[str, Any]:
        row = {"claim": self.claim.to_dict(), "status": self.status, "verified": self.verified,
                "support": round(self.support, 3), "contradiction": round(self.contradiction, 3),
                "rationale": self.rationale, "broadened_to": self.broadened_to,
                "dependency_schema_version": 2,
                "subject_dependency": dict(self.subject_dependency) if isinstance(self.subject_dependency, Mapping) else None,
                "object_dependency": dict(self.object_dependency) if isinstance(self.object_dependency, Mapping) else None,
                "evidence": [e.to_dict() for e in self.evidence]}
        if self.original_image_identity is not None:
            row["original_image_identity"] = dict(self.original_image_identity)
        return row


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class VLMError(RuntimeError):
    """Base class for model-call failures."""


class VLMUnavailable(VLMError):
    """Model cannot be used (missing key, dependency, weights, or no network)."""


class VLMAuthError(VLMError):
    """Credentials rejected."""


class VLMRateLimit(VLMError):
    """Provider rate-limited the request after all retries."""


class UnsupportedTask(VLMError):
    """The model cannot perform the requested task (e.g. BLIP asked a question)."""


class BudgetExceeded(RuntimeError):
    """The configured model-call / cost budget would be exceeded."""


def short(text: str, n: int = 160) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def uniq(seq: Sequence[str]) -> List[str]:
    seen, out = set(), []
    for s in seq:
        k = s.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(s.strip())
    return out
