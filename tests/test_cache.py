from src.services.cache import ResponseCache


def test_hit_needs_the_same_question_and_version():
    cache = ResponseCache()
    cache.set_cache("q", "answer", ["about.md"], "v1")

    assert cache.get_cache("q", "v1") == ("answer", ["about.md"])
    assert cache.get_cache("q ", "v1") is None
    assert cache.get_cache("q", "v2") is None


def test_entries_expire(mocker):
    clock = mocker.patch("src.services.cache.time").monotonic
    clock.return_value = 1000.0
    cache = ResponseCache(ttl_seconds=10)
    cache.set_cache("q", "answer", ["about.md"], "v1")

    clock.return_value = 1010.0

    assert cache.get_cache("q", "v1") is None


def test_full_cache_drops_the_oldest_entry():
    cache = ResponseCache(max_entries=2)
    for question in ("a", "b", "c"):
        cache.set_cache(question, question.upper(), [], "v1")

    assert cache.get_cache("a", "v1") is None
    assert cache.get_cache("c", "v1") == ("C", [])
