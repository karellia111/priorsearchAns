"""Settings, discovery, incremental indexing and search, with the model-free hash encoder."""

from __future__ import annotations

from pathlib import Path

import pytest

from priorsearch import corpus, store
from priorsearch import settings as settings_mod
from priorsearch.bench import load_labels, path_hits
from priorsearch.bench import run as run_bench
from priorsearch.embed import hash_encode
from priorsearch.search import Searcher


@pytest.mark.parametrize(
    ("pattern", "path", "expected"),
    [
        ("**/*.md", "a.md", True),
        ("**/*.md", "a/b/c.md", True),
        ("*.md", "a/b.md", False),
        ("research/*", "research/x", True),
        ("research/*", "research/x/y", False),
        ("**/*holdout*/**", "data/x_holdout/y.md", True),
        ("**/*holdout*", "docs/x_holdout.md", True),
    ],
)
def test_glob(pattern: str, path: str, expected: bool) -> None:
    assert settings_mod.matches(pattern, path) is expected


def test_defaults_without_a_settings_file(tmp_path: Path) -> None:
    s = settings_mod.load(tmp_path)
    assert s.model == "BAAI/bge-m3" and s.topic_roots == ("*",) and s.registry_dir == "experiments"


def test_bad_settings_are_rejected(tmp_path: Path) -> None:
    (tmp_path / settings_mod.SETTINGS_FILE).write_text('[index]\ninclude = ["*.md"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="glob"):
        settings_mod.load(tmp_path)


def test_discovery_skips_hidden_pruned_excluded(settings) -> None:
    sources = {s.relative: s for s in corpus.discover_sources(settings)}
    assert "baseline/run.py" in sources and sources["baseline/run.py"].kind == "code"
    assert sources["logs/attempts.jsonl"].per_line and sources["logs/attempts.jsonl"].kind == "attempt"
    assert ".env" not in sources
    assert not any(p.startswith("node_modules/") for p in sources)
    assert not any("holdout" in p for p in sources)


def test_jsonl_lines_are_separate_chunks(settings) -> None:
    source = next(s for s in corpus.discover_sources(settings) if s.per_line)
    chunks = corpus.chunk_source(source, (settings.root / source.relative).read_text(encoding="utf-8"))
    assert [c.start_line for c in chunks] == [1, 3]


def test_topics_merge_names_and_use_spec_docs(settings) -> None:
    topics = {t.name: t for t in corpus.discover_topics(settings)}
    assert {"baseline", "soil_moisture", "reaction_time", "research", "docs", "logs"} <= set(topics)
    assert "reaction_time_holdout" not in topics and "node_modules" not in topics
    assert "Calibration threshold rules" in topics["soil_moisture"].text


def test_incremental_update_and_search(settings) -> None:
    first = store.update(settings, hash_encode)
    assert first["updated"] == first["files"] > 0 and first["embedded"] > 0
    second = store.update(settings, hash_encode)
    assert (second["updated"], second["embedded"], second["topics_embedded"]) == (0, 0, 0)
    (settings.root / "baseline/README.md").write_text("# Baseline\nRewritten.\n", encoding="utf-8")
    (settings.root / "baseline/run.py").unlink()
    third = store.update(settings, hash_encode)
    assert (third["updated"], third["removed"]) == (1, 1)

    result = Searcher(settings, hash_encode).search("soil moisture sensor drift after rain")
    assert result["topics"][0]["topic"] == "soil_moisture"
    paths = [f["path"] for f in result["files"]]
    assert len(paths) == len(set(paths))  # one hit per file
    assert any(k["path"].startswith("research/soil_moisture") for k in result["keyword"])


def test_model_change_requires_rebuild(settings) -> None:
    store.update(settings, hash_encode)
    with pytest.raises(RuntimeError, match="Delete the file"):
        store.connect(settings.db_path, "another/model")


def test_query_validation(settings) -> None:
    store.update(settings, hash_encode)
    searcher = Searcher(settings, hash_encode)
    for bad in ("", "  ", "x" * 4001):
        with pytest.raises(ValueError):
            searcher.search(bad)


def test_bench_on_labels(settings, tmp_path: Path) -> None:
    store.update(settings, hash_encode)
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        '{"query": "soil moisture sensor drift", "targets": ["soil_moisture"], "exclude": ["logs/"]}\n'
        '{"query": "caffeine reaction time", "targets": ["reaction_time"]}\n',
        encoding="utf-8",
    )
    report = run_bench(Searcher(settings, hash_encode), load_labels(labels))
    assert report["cases"] == 2 and report["summary"]["topics"]["R@1"] == 1.0
    assert path_hits("research/reaction-time/x.md", ["reaction_time"]) and path_hits(
        "docs/soil_moisture_spec.md", ["soil_moisture"]
    )
    assert not path_hits("docs/other.md", ["soil_moisture"])
