from pathlib import Path

import numpy as np
import pytest

from src.config.settings import settings
from src.core.pii import PIIMasker
from src.services.local_index import LocalIndex


def make_index(tmp_path, **files):
    for name, text in files.items():
        (tmp_path / f"{name}.md").write_text(text, encoding="utf-8")
    return LocalIndex(str(tmp_path))


def fake_embed(vectors):
    async def embed(self, texts):
        return np.array([next(v for key, v in vectors.items() if key in t) for t in texts], dtype=float)

    return embed


@pytest.mark.asyncio
async def test_search_ranks_by_similarity(tmp_path, mocker):
    index = make_index(tmp_path, a="apples", b="bananas", c="cherries")
    mocker.patch.object(settings, "gemini_api_key", "k")
    mocker.patch.object(LocalIndex, "_embed", fake_embed(
        {"apples": [1, 0], "bananas": [0, 1], "cherries": [0.7, 0.7], "question": [0, 1]}
    ))

    results = await index.search("question", n_results=2)

    assert [r["metadata"]["file_name"] for r in results] == ["b.md", "c.md"]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [None, "k"])
async def test_search_without_embeddings_returns_the_whole_corpus(tmp_path, mocker, key):
    index = make_index(tmp_path, a="apples", b="bananas", c="cherries")
    mocker.patch.object(settings, "gemini_api_key", key)
    mocker.patch.object(LocalIndex, "_embed", side_effect=RuntimeError("down"))

    results = await index.search("question", n_results=1)

    assert len(results) == 3


@pytest.mark.asyncio
async def test_search_caps_chunks_per_document(tmp_path, mocker):
    index = make_index(tmp_path, a="apples", b="bananas")
    index.chunks[1:1] = [{**index.chunks[0], "id": f"a{i}"} for i in (1, 2)]
    mocker.patch.object(settings, "gemini_api_key", "k")
    mocker.patch.object(LocalIndex, "_embed", fake_embed({"apples": [1, 0], "bananas": [0, 1], "question": [1, 0]}))

    results = await index.search("question", n_results=3)

    assert [r["metadata"]["file_name"] for r in results] == ["a.md", "a.md", "b.md"]


def test_index_version_follows_the_documents(tmp_path):
    before = make_index(tmp_path, a="apples").index_version()
    assert make_index(tmp_path, a="apples").index_version() == before
    assert make_index(tmp_path, a="pears").index_version() != before


def test_loading_masks_personal_data_and_rejects_an_empty_folder(tmp_path):
    with pytest.raises(ValueError):
        LocalIndex(str(tmp_path))
    index = make_index(tmp_path, a="Call (84) 91234-5678")
    assert "91234" not in index.chunks[0]["content"]


def test_published_portfolio_carries_no_personal_data():
    files = sorted(Path(settings.portfolio_dir).glob("*.md"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert PIIMasker().mask_text(text) == text, path.name
        assert "PRIVATE" not in text, path.name
