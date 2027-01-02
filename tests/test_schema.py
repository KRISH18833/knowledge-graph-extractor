"""Tests for src.schema."""

import pytest

from src.schema import (
    ENTITY_TYPES,
    KNOWN_BAD_PATTERNS,
    RELATION_SIGNATURES,
    RELATION_TYPES,
    direction_warnings,
    entity_key,
    validate_extraction,
)

_BAD_SURFACE_NAMES = {
    "intel": "Intel",
    "marvell": "Marvell Technology Group",
    "realsense": "RealSense",
    "tower semiconductor": "Tower Semiconductor",
    "sk hynix": "SK Hynix",
    "tsmc": "TSMC",
    "transmeta": "Transmeta",
}


def test_validate_extraction_keeps_valid_relation_and_drops_unknown_relation_type():
    data = {
        "entities": [
            {"name": "Intel", "type": "Organisation"},
            {"name": "Nvidia", "type": "Organisation"},
        ],
        "relations": [
            {
                "subject": "Intel",
                "relation": "competes_with",
                "object": "Nvidia",
                "evidence": "Intel competes with Nvidia",
            },
            {
                "subject": "Intel",
                "relation": "bought",
                "object": "Nvidia",
                "evidence": "Intel bought Nvidia",
            },
        ],
    }

    cleaned, reasons = validate_extraction(data)

    assert cleaned["relations"] == [
        {
            "subject": "Intel",
            "relation": "competes_with",
            "object": "Nvidia",
            "evidence": "Intel competes with Nvidia",
        }
    ]
    assert len(reasons) == 1
    assert "unknown relation type" in reasons[0]
    assert "bought" in reasons[0]
    assert len(cleaned["entities"]) == 2


def test_validate_extraction_drops_relation_with_disallowed_type_pair():
    data = {
        "entities": [
            {"name": "Morris Chang", "type": "Person"},
            {"name": "Taiwan", "type": "Place"},
        ],
        "relations": [
            {
                "subject": "Morris Chang",
                "relation": "located_in",
                "object": "Taiwan",
                "evidence": "Morris Chang was born in Taiwan",
            }
        ],
    }

    assert ("Person", "Place") not in RELATION_SIGNATURES["located_in"]

    cleaned, reasons = validate_extraction(data)

    assert cleaned["relations"] == []
    assert len(reasons) == 1
    assert "not allowed" in reasons[0]
    assert "(Person, Place)" in reasons[0]


def test_validate_extraction_drops_self_relation():
    data = {
        "entities": [{"name": "Intel", "type": "Organisation"}],
        "relations": [
            {
                "subject": "Intel",
                "relation": "acquired",
                "object": "intel",
                "evidence": "Intel acquired itself",
            }
        ],
    }

    cleaned, reasons = validate_extraction(data)

    assert cleaned["relations"] == []
    assert len(reasons) == 1
    assert "self-relation" in reasons[0]


def test_entity_key_matches_case_and_punctuation_variants():
    assert entity_key("Intel Corp.") == entity_key("intel corp")
    assert entity_key("Intel Corp.") == "intel corp"
    assert entity_key("  Moore's   law ") == "moores law"


def test_validate_extraction_filters_bad_entities_and_dangling_relations():
    data = {
        "entities": [
            {"name": "Intel", "type": "Organisation"},
            {"name": "  ", "type": "Person"},
            {"name": "Mystery", "type": "Company"},
        ],
        "relations": [
            {
                "subject": "Intel",
                "relation": "acquired",
                "object": "Mystery",
                "evidence": "Intel acquired Mystery",
            },
            {
                "subject": "Intel",
                "relation": "acquired",
                "object": "Nobody",
                "evidence": "Intel acquired Nobody",
            },
        ],
    }

    cleaned, reasons = validate_extraction(data)

    assert cleaned["entities"] == [{"name": "Intel", "type": "Organisation"}]
    assert cleaned["relations"] == []
    assert len(reasons) == 4
    assert any("empty name" in reason for reason in reasons)
    assert any("unknown entity type" in reason for reason in reasons)
    assert any("object 'Mystery' is not among the kept entities" in reason for reason in reasons)
    assert any("object 'Nobody' is not among the kept entities" in reason for reason in reasons)


def test_schema_tables_are_consistent():
    assert set(RELATION_SIGNATURES) == set(RELATION_TYPES)
    for pairs in RELATION_SIGNATURES.values():
        for subject_type, object_type in pairs:
            assert subject_type in ENTITY_TYPES
            assert object_type in ENTITY_TYPES


def test_direction_warnings_flags_seller_as_subject_for_acquired():
    relations = [
        {
            "subject": "Samsung",
            "relation": "acquired",
            "object": "Seagate",
            "evidence": "Samsung sold its hard disk division to Seagate in 2011.",
        },
        {
            "subject": "Seagate",
            "relation": "acquired",
            "object": "Samsung",
            "evidence": "Samsung sold its hard disk division to Seagate in 2011.",
        },
        {
            "subject": "Intel",
            "relation": "acquired",
            "object": "Altera",
            "evidence": "Intel acquired Altera in 2015.",
        },
    ]

    warnings = direction_warnings(relations)

    assert len(warnings) == 1
    assert "Samsung" in warnings[0]
    assert "acquired" in warnings[0]
    assert len(relations) == 3


def test_direction_warnings_flags_succeeded_by_object_not_after_verb():
    relations = [
        {
            "subject": "Andy Grove",
            "relation": "succeeded_by",
            "object": "Gordon Moore",
            "evidence": "Moore handed over his position as CEO to Andy Grove in 1987.",
        },
        {
            "subject": "Gordon Moore",
            "relation": "succeeded_by",
            "object": "Andy Grove",
            "evidence": "In 1987, Gordon Moore handed over the CEO role to Andy Grove.",
        },
        {
            "subject": "Andy Grove",
            "relation": "succeeded_by",
            "object": "Craig Barrett",
            "evidence": "Grove succeeded Moore as chairman, and Craig Barrett took over.",
        },
    ]

    warnings = direction_warnings(relations)

    assert len(warnings) == 2
    assert all("succeeded_by" in warning for warning in warnings)
    assert any("Andy Grove" in warning and "Gordon Moore" in warning for warning in warnings)
    assert any("Craig Barrett" in warning for warning in warnings)


@pytest.mark.parametrize(
    "relation, subject_pattern, object_pattern, reason",
    KNOWN_BAD_PATTERNS,
)
def test_validate_extraction_drops_known_bad_pattern(
    relation, subject_pattern, object_pattern, reason
):
    subject = _BAD_SURFACE_NAMES[subject_pattern].upper()
    obj = _BAD_SURFACE_NAMES[object_pattern].upper()
    data = {
        "entities": [
            {"name": subject, "type": "Organisation"},
            {"name": obj, "type": "Organisation"},
        ],
        "relations": [
            {
                "subject": subject,
                "relation": relation,
                "object": obj,
                "evidence": "known bad edge",
            }
        ],
    }

    cleaned, reasons = validate_extraction(data)

    assert cleaned["relations"] == []
    assert len(reasons) == 1
    assert "known bad pattern" in reasons[0]
    assert reason in reasons[0]
