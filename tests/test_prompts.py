"""Tests for src.prompts."""

from src.prompts import EXTRACTION_PROMPT
from src.schema import ENTITY_TYPES, RELATION_TYPES


def test_prompt_formats_and_lists_every_schema_type():
    rendered = EXTRACTION_PROMPT.format(text="SAMPLE TEXT ABOUT INTEL")

    assert "{text}" in EXTRACTION_PROMPT
    assert "SAMPLE TEXT ABOUT INTEL" in rendered
    assert "{{" not in rendered
    assert "}}" not in rendered
    for entity_type in ENTITY_TYPES:
        assert entity_type in rendered
    for relation_type in RELATION_TYPES:
        assert relation_type in rendered


def test_prompt_requires_json_only_output_with_evidence():
    rendered = EXTRACTION_PROMPT.format(text="SAMPLE TEXT")

    assert (
        '{"entities": [{"name": str, "type": str}], '
        '"relations": [{"subject": str, "relation": str, "object": str, "evidence": str}]}'
    ) in rendered
    assert "no markdown code fences" in rendered
    assert "no commentary" in rendered
    assert 'copied verbatim from the text' in rendered
    assert "Extract only facts stated in the text" in rendered
    assert "most complete name" in rendered
    assert "skip relations you are not confident about" in rendered


def test_prompt_forbids_spin_offs_and_uncompleted_agreements_as_acquired():
    rendered = EXTRACTION_PROMPT.format(text="SAMPLE TEXT")
    lowered = rendered.lower()

    assert "spin-offs, renamings and sales of divisions are not acquisitions" in lowered
    assert "agreement to buy without completion" in lowered
    assert 'must not be recorded as "acquired"' in lowered


def test_prompt_gives_direction_rules_and_succeeded_by_worked_example():
    rendered = EXTRACTION_PROMPT.format(text="SAMPLE TEXT")

    assert "acquired: the subject is the company that bought" in rendered
    assert "object is the company that was bought" in rendered
    assert "seller is the object and the buyer is the subject" in rendered
    assert "succeeded_by: the subject is the predecessor" in rendered
    assert "object is the successor" in rendered
    assert "older role-holder who was replaced by Y" in rendered
    assert "part_of: the subject is the smaller unit" in rendered
    assert "object is the larger whole" in rendered
    assert (
        '"In 1987, Gordon Moore handed the CEO role to Andy Grove" gives '
        '{"subject": "Gordon Moore", "relation": "succeeded_by", '
        '"object": "Andy Grove"}.'
    ) in rendered
