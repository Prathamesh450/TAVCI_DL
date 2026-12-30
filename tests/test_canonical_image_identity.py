import hashlib
import json

import pytest
from PIL import Image

from src.vision_types import (
    ORIGINAL_IMAGE_COLOR_REPRESENTATION,
    ORIGINAL_IMAGE_IDENTITY_SCHEMA,
    TARGET_OPERATION_V2_FIELDS,
    TARGET_OPERATION_V3_FIELDS,
    OriginalImageEvidenceContext,
    canonical_original_image_identity,
    original_image_identity_sha256_from_parts,
    target_operation_sha256,
)


def test_same_flattened_rgb_bytes_but_different_dimensions_have_distinct_complete_identity():
    target = Image.new("RGB", (100, 100), "white")
    substitute = Image.frombytes("RGB", (50, 200), target.tobytes())

    target_identity = canonical_original_image_identity(target)
    substitute_identity = canonical_original_image_identity(substitute)

    assert target.size == (100, 100)
    assert substitute.size == (50, 200)
    assert target.tobytes() == substitute.tobytes()
    assert target_identity.pixel_sha256 == substitute_identity.pixel_sha256
    assert target_identity.sha256 != substitute_identity.sha256


def test_same_dimensions_with_different_pixels_have_distinct_identity():
    first = canonical_original_image_identity(Image.new("RGB", (7, 5), "white"))
    second = canonical_original_image_identity(Image.new("RGB", (7, 5), "black"))
    assert first.pixel_sha256 != second.pixel_sha256
    assert first.sha256 != second.sha256


def test_identical_decoded_rgb_image_identity_is_deterministic():
    image = Image.new("RGB", (9, 4), (17, 83, 211))
    assert canonical_original_image_identity(image) == canonical_original_image_identity(image.copy())


def test_different_source_modes_with_same_canonical_rgb_content_have_same_identity():
    grayscale = Image.new("L", (8, 3), 128)
    rgb = Image.new("RGB", (8, 3), (128, 128, 128))
    assert canonical_original_image_identity(grayscale) == canonical_original_image_identity(rgb)


def test_identity_payload_is_versioned_domain_separated_and_explicitly_serialized():
    image = Image.new("RGB", (2, 3), "black")
    identity = canonical_original_image_identity(image)
    expected_payload = json.dumps({
        "color_representation": "RGB", "height": 3,
        "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "schema": ORIGINAL_IMAGE_IDENTITY_SCHEMA, "width": 2,
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    expected = hashlib.sha256(b"TAVCI\x00ORIGINAL-IMAGE-IDENTITY\x00" + expected_payload).hexdigest()
    assert identity.schema == "tavci-original-image-identity-v1"
    assert identity.color_representation == ORIGINAL_IMAGE_COLOR_REPRESENTATION
    assert identity.sha256 == expected
    with pytest.raises(ValueError, match="invalid canonical original-image identity fields"):
        original_image_identity_sha256_from_parts(identity.pixel_sha256, 2, 3, "RGB", "v2")


@pytest.mark.parametrize("width,height", [(0, 1), (-1, 1), (1, 0), (1, -1), (True, 1), (1.0, 1)])
def test_invalid_dimensions_are_rejected(width, height):
    with pytest.raises(ValueError, match="invalid canonical original-image identity fields"):
        original_image_identity_sha256_from_parts("a" * 64, width, height)


@pytest.mark.parametrize("color", ["", "RGB8", "RGBA", None, 7])
def test_invalid_color_representation_is_rejected(color):
    with pytest.raises(ValueError, match="invalid canonical original-image identity fields"):
        original_image_identity_sha256_from_parts("a" * 64, 1, 1, color)


@pytest.mark.parametrize("digest", ["", "a" * 63, "a" * 65, "g" * 64, None, 4])
def test_malformed_pixel_digest_is_rejected(digest):
    with pytest.raises(ValueError, match="invalid canonical original-image identity fields"):
        original_image_identity_sha256_from_parts(digest, 1, 1)


def test_context_fingerprint_binds_full_canonical_identity_and_detector_records():
    image = Image.new("RGB", (12, 6), "white")
    context = OriginalImageEvidenceContext.from_image(image, [])
    alternate = OriginalImageEvidenceContext.from_image(
        Image.frombytes("RGB", (6, 12), image.tobytes()), [])
    assert context.image_rgb_sha256 == alternate.image_rgb_sha256
    assert context.original_image_identity_sha256 != alternate.original_image_identity_sha256
    assert context.context_id != alternate.context_id


def test_v2_operation_hash_keeps_historical_serialization_while_v3_binds_identity_fields():
    operation = {field: None for field in TARGET_OPERATION_V2_FIELDS}
    operation.update({"operation_schema_version": 2, "namespace": "target_specific",
                      "condition_id": "E", "operation_type": "original_image_target_inspection",
                      "run_uuid": "run", "claim_id": "claim", "assertion_key": "a" * 64,
                      "policy_version": "policy", "prompt_sha256": "b" * 64,
                      "model_id": "qwen", "provider": "llama.cpp-local",
                      "model_family": "qwen", "image_sha256": "c" * 64})
    payload = {field: operation[field] for field in TARGET_OPERATION_V2_FIELDS}
    legacy = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert target_operation_sha256(operation) == legacy

    v3 = dict(operation, operation_schema_version=3,
              original_image_identity_schema=ORIGINAL_IMAGE_IDENTITY_SCHEMA,
              original_image_identity_sha256="d" * 64, image_width=10, image_height=9,
              image_color_representation="RGB", original_image_context_id="e" * 64)
    assert all(field in v3 for field in TARGET_OPERATION_V3_FIELDS)
    original_hash = target_operation_sha256(v3)
    v3["image_width"] = 11
    assert target_operation_sha256(v3) != original_hash
