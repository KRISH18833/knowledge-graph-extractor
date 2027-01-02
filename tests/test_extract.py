"""Tests for src.extract using a fake Gemini client (no network)."""

import json
import logging

import pytest

import src.extract as extract_mod
from src.extract import (
    extract_chunk,
    extract_corpus,
    extract_file,
    extract_missed_entities,
)


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self.outcomes:
            raise AssertionError("Fake client received an unexpected API call")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, str):
            return FakeResponse(outcome)
        return FakeResponse(json.dumps(outcome))


class FakeClient:
    def __init__(self, outcomes):
        self.models = FakeModels(outcomes)


@pytest.fixture
def fake_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(extract_mod.time, "sleep", sleeps.append)
    return sleeps


def _main_response(entities=(), relations=()):
    return {"entities": list(entities), "relations": list(relations)}


def test_extract_chunk_retries_503_and_succeeds_on_second_attempt(fake_sleep):
    expected = _main_response(
        entities=[{"name": "Intel", "type": "Organisation"}],
        relations=[],
    )
    client = FakeClient([RuntimeError("503 UNAVAILABLE: high demand"), expected])

    result = extract_chunk(client, "Intel was founded in 1968.", "test-model")

    assert result == expected
    assert result.failed is False
    assert fake_sleep == [2]
    assert len(client.models.calls) == 2
    call = client.models.calls[0]
    assert call["model"] == "test-model"
    assert call["config"].response_mime_type == "application/json"
    assert "Intel was founded in 1968." in call["contents"]


def test_extract_chunk_returns_empty_result_after_retries_are_exhausted(
    fake_sleep, caplog
):
    # One initial attempt plus three retries (2s, 4s, 8s).
    client = FakeClient([RuntimeError("429 RESOURCE_EXHAUSTED")] * 4)

    with caplog.at_level(logging.WARNING):
        result = extract_chunk(client, "Some text.", "test-model")

    assert result == {"entities": [], "relations": []}
    assert result.failed is True
    assert len(client.models.calls) == 4
    assert fake_sleep == [2, 4, 8]
    assert any("returning empty result" in record.message for record in caplog.records)


def test_extract_chunk_retries_json_parse_errors_and_empty_replies(fake_sleep):
    expected = _main_response(entities=[{"name": "Nvidia", "type": "Organisation"}])
    client = FakeClient(["not valid json", "", expected])

    result = extract_chunk(client, "Nvidia designs GPUs.", "test-model")

    assert result == expected
    assert fake_sleep == [2, 4]
    assert len(client.models.calls) == 3


def test_extract_chunk_does_not_retry_non_transient_errors(fake_sleep):
    client = FakeClient([RuntimeError("400 INVALID_ARGUMENT: bad request")])

    result = extract_chunk(client, "Some text.", "test-model")

    assert result == {"entities": [], "relations": []}
    assert result.failed is True
    assert fake_sleep == []
    assert len(client.models.calls) == 1


def test_extract_missed_entities_returns_new_entity_list(fake_sleep):
    missed = [{"name": "Carver Mead", "type": "Person"}]
    client = FakeClient([{"entities": missed}])

    result = extract_missed_entities(
        client, "Carver Mead popularised Moore's law.", ["Gordon Moore"], "test-model"
    )

    assert result == missed
    assert result.failed is False
    prompt = client.models.calls[0]["contents"]
    assert "Carver Mead popularised Moore's law." in prompt
    assert "Gordon Moore" in prompt
    assert client.models.calls[0]["config"].response_mime_type == "application/json"


def test_extract_file_merges_two_chunks_with_recall_and_tags_source_file(
    tmp_path, monkeypatch, fake_sleep
):
    monkeypatch.setattr(extract_mod, "CHUNK_MAX_CHARS", 220)
    monkeypatch.setattr(extract_mod, "CHUNK_OVERLAP", 30)
    monkeypatch.setattr(extract_mod, "CHUNK_DELAY_SECONDS", 1.0)

    paragraph = "Gordon Moore co-founded Intel Corporation with Robert Noyce in 1968. " * 2
    second = "Intel Corporation later acquired another chip company in California. " * 2
    path = tmp_path / "sample.txt"
    path.write_text(f"{paragraph}\n\n{second}", encoding="utf-8")

    main_one = _main_response(
        entities=[
            {"name": "Intel Corporation", "type": "Organisation"},
            {"name": "Nvidia", "type": "Organisation"},
        ],
        relations=[
            {
                "subject": "Intel Corporation",
                "relation": "competes_with",
                "object": "Nvidia",
                "evidence": "Intel competes with Nvidia",
            }
        ],
    )
    recall_one = _main_response(entities=[{"name": "Gordon Moore", "type": "Person"}])
    main_two = _main_response(
        entities=[
            {"name": "Intel Corporation", "type": "Organisation"},
            {"name": "Fairchild Semiconductor", "type": "Organisation"},
        ],
        relations=[
            {
                "subject": "Intel Corporation",
                "relation": "acquired",
                "object": "Fairchild Semiconductor",
                "evidence": "Intel acquired Fairchild Semiconductor",
            }
        ],
    )
    recall_two = _main_response(entities=[{"name": "Robert Noyce", "type": "Person"}])
    client = FakeClient([main_one, recall_one, main_two, recall_two])

    result = extract_file(client, path, "test-model")

    assert len(result["chunks"]) == 2
    assert fake_sleep == [1.0]
    assert len(client.models.calls) == 4
    # The recall pass was shown the names already found in each chunk.
    assert "Intel Corporation, Nvidia" in client.models.calls[1]["contents"]
    assert "Intel Corporation, Fairchild Semiconductor" in client.models.calls[3]["contents"]

    entities = {(entity["name"], entity["chunk_index"], entity["source_file"]) for entity in result["entities"]}
    assert entities == {
        ("Intel Corporation", 0, "sample.txt"),
        ("Nvidia", 0, "sample.txt"),
        ("Gordon Moore", 0, "sample.txt"),
        ("Fairchild Semiconductor", 1, "sample.txt"),
        ("Robert Noyce", 1, "sample.txt"),
    }
    relations = {
        (relation["subject"], relation["relation"], relation["object"], relation["chunk_index"], relation["source_file"])
        for relation in result["relations"]
    }
    assert relations == {
        ("Intel Corporation", "competes_with", "Nvidia", 0, "sample.txt"),
        ("Intel Corporation", "acquired", "Fairchild Semiconductor", 1, "sample.txt"),
    }

    assert result["source_file"] == "sample.txt"
    first, second_record = result["chunks"]
    assert first["chunk_index"] == 0 and second_record["chunk_index"] == 1
    assert first["raw"] == main_one
    assert first["missed_entities"] == recall_one["entities"]
    assert {entity["name"] for entity in first["validated"]["entities"]} == {
        "Intel Corporation",
        "Nvidia",
        "Gordon Moore",
    }
    assert second_record["raw"] == main_two
    assert second_record["missed_entities"] == recall_two["entities"]
    assert len(second_record["validated"]["entities"]) == 3
    assert len(second_record["validated"]["relations"]) == 1
    assert first["failed"] is False and second_record["failed"] is False
    assert first["drop_reasons"] == [] and second_record["drop_reasons"] == []

    stats = result["stats"]
    assert stats["chunks_processed"] == 2
    assert stats["chunks_failed"] == 0
    assert stats["entities_raw"] == 6
    assert stats["relations_raw"] == 2
    assert stats["entities_validated"] == 6  # Intel appears in both chunks
    assert stats["entities_kept"] == 5  # deduplicated at file level
    assert stats["relations_kept"] == 2
    assert stats["dropped_total"] == 0
    assert stats["drop_reasons"] == {}


def test_extract_file_counts_failed_chunks_and_validation_drops(
    tmp_path, monkeypatch, fake_sleep
):
    monkeypatch.setattr(extract_mod, "CHUNK_MAX_CHARS", 6000)
    monkeypatch.setattr(extract_mod, "CHUNK_OVERLAP", 500)
    monkeypatch.setattr(extract_mod, "CHUNK_DELAY_SECONDS", 0)
    path = tmp_path / "bad.txt"
    path.write_text("A short text about Intel and Mystery.", encoding="utf-8")

    # First chunk: main extraction fails four times, recall still runs.
    # Second chunk: main result contains one bad entity and two bad relations.
    first_attempts = [RuntimeError("503 UNAVAILABLE")] * 4
    recall_after_failure = _main_response(entities=[])
    bad_main = _main_response(
        entities=[
            {"name": "Intel", "type": "Organisation"},
            {"name": "Mystery", "type": "Company"},
        ],
        relations=[
            {"subject": "Intel", "relation": "acquired", "object": "Mystery", "evidence": "x"},
            {"subject": "Intel", "relation": "bought", "object": "Intel", "evidence": "y"},
        ],
    )
    recall_empty = _main_response(entities=[])
    monkeypatch.setattr(extract_mod, "chunk_text", lambda text, max_chars, overlap: ["chunk one", "chunk two"])
    client = FakeClient([*first_attempts, recall_after_failure, bad_main, recall_empty])

    result = extract_file(client, path, "test-model")

    stats = result["stats"]
    assert stats["chunks_processed"] == 2
    assert stats["chunks_failed"] == 1
    assert result["chunks"][0]["failed"] is True
    assert result["chunks"][1]["failed"] is False
    assert result["entities"] == [
        {"name": "Intel", "type": "Organisation", "source_file": "bad.txt", "chunk_index": 1}
    ]
    assert stats["entities_raw"] == 2
    assert stats["entities_dropped"] == 1
    assert stats["relations_raw"] == 2
    assert stats["relations_dropped"] == 2
    assert stats["dropped_total"] == 3
    assert stats["drop_reasons"] == {
        "relation: unknown relation type": 1,
        "entity: unknown entity type": 1,
        "relation: endpoint is not a kept entity": 1,
    }
    assert fake_sleep == [2, 4, 8]


def test_extract_corpus_writes_outputs_skips_existing_and_honours_force(
    tmp_path, monkeypatch, fake_sleep
):
    monkeypatch.setattr(extract_mod, "CHUNK_DELAY_SECONDS", 0)
    corpus_dir = tmp_path / "corpus"
    out_dir = tmp_path / "out"
    corpus_dir.mkdir()
    (corpus_dir / "a.txt").write_text("Intel was founded in 1968.", encoding="utf-8")
    (corpus_dir / "b.txt").write_text("Nvidia designs graphics chips.", encoding="utf-8")

    def outcomes_for(name):
        return [
            _main_response(entities=[{"name": name, "type": "Organisation"}]),
            _main_response(entities=[]),
        ]

    client = FakeClient(outcomes_for("Intel") + outcomes_for("Nvidia"))
    summary = extract_corpus(
        corpus_dir=corpus_dir, model="fake-model", out_dir=out_dir, client=client
    )

    assert list(summary) == ["a", "b"]
    assert summary["a"]["entities_kept"] == 1
    assert summary["a"]["skipped"] is False
    assert summary["b"]["source_file"] == "b.txt"
    extractions = out_dir / "extractions"
    assert sorted(path.name for path in extractions.iterdir()) == ["a.json", "b.json"]

    saved = json.loads((extractions / "a.json").read_text(encoding="utf-8"))
    assert saved["source_file"] == "a.txt"
    assert saved["model"] == "fake-model"
    assert saved["entities"] == [
        {"name": "Intel", "type": "Organisation", "source_file": "a.txt", "chunk_index": 0}
    ]
    assert len(saved["chunks"]) == 1
    assert saved["chunks"][0]["validated"]["entities"] == [
        {"name": "Intel", "type": "Organisation"}
    ]
    assert saved["chunks"][0]["raw"]["entities"] == [{"name": "Intel", "type": "Organisation"}]
    assert saved["chunks"][0]["missed_entities"] == []
    assert saved["stats"]["chunks_processed"] == 1
    assert len(client.models.calls) == 4

    # Existing outputs are skipped without any API calls.
    skipping_client = FakeClient([])
    skipped = extract_corpus(
        corpus_dir=corpus_dir, model="fake-model", out_dir=out_dir, client=skipping_client
    )
    assert list(skipped) == ["a", "b"]
    assert all(entry["skipped"] is True for entry in skipped.values())
    assert skipped["a"]["entities_kept"] == 1
    assert skipping_client.models.calls == []

    # --force re-extracts both files.
    forced_client = FakeClient(outcomes_for("Intel") + outcomes_for("Nvidia"))
    forced = extract_corpus(
        corpus_dir=corpus_dir,
        model="fake-model",
        out_dir=out_dir,
        force=True,
        client=forced_client,
    )
    assert all(entry["skipped"] is False for entry in forced.values())
    assert len(forced_client.models.calls) == 4


def test_extract_corpus_can_limit_to_named_files(
    tmp_path, monkeypatch, fake_sleep
):
    monkeypatch.setattr(extract_mod, "CHUNK_DELAY_SECONDS", 0)
    corpus_dir = tmp_path / "corpus"
    out_dir = tmp_path / "out"
    corpus_dir.mkdir()
    (corpus_dir / "a.txt").write_text("Intel was founded in 1968.", encoding="utf-8")
    (corpus_dir / "b.txt").write_text("Nvidia designs graphics chips.", encoding="utf-8")

    client = FakeClient(
        [
            _main_response(entities=[{"name": "Nvidia", "type": "Organisation"}]),
            _main_response(entities=[]),
        ]
    )
    summary = extract_corpus(
        corpus_dir=corpus_dir,
        model="fake-model",
        out_dir=out_dir,
        client=client,
        files=["b.txt"],
    )

    assert list(summary) == ["b"]
    assert summary["b"]["skipped"] is False
    assert sorted(path.name for path in (out_dir / "extractions").iterdir()) == ["b.json"]
    assert len(client.models.calls) == 2
