"""Regression tests for two OpenAI/OpenRouter model-picker bugs.

Bug 1 — OpenAI picker dumped the raw ``/v1/models`` catalog
    ``provider_model_ids("openai")`` hit ``api.openai.com/v1/models`` and
    returned the full 120+ entry catalog (embeddings, whisper, tts, dall-e,
    moderation, gpt-3.5, …). The ``hermes model`` CLI shows only the curated
    agentic list. The picker now intersects the live default-endpoint catalog
    with the curated list (preserving curated order) so both surfaces match.
    Custom OpenAI-compatible endpoints (proxies, gateways) keep the live list
    verbatim so discovery still works.

Bug 2 — OpenRouter appeared authenticated whenever OPENAI_API_KEY was set
    OpenRouter's HermesOverlay carried ``extra_env_vars=("OPENAI_API_KEY",)``.
    ``list_authenticated_providers`` reads ``extra_env_vars`` to decide whether
    a provider has credentials, so any OpenAI user saw a phantom OpenRouter
    row. The overlay entry is removed; runtime credential resolution still
    falls back to OPENAI_API_KEY for explicitly-selected OpenRouter (handled
    in runtime_provider.py, independent of the overlay).
"""

from unittest.mock import patch

import pytest


from hermes_cli import models as M


# --- Bug 1: default OpenAI endpoint filters to curated agentic models -------

def test_default_openai_endpoint_filters_to_curated(monkeypatch):
    """The 126-model /v1/models dump is intersected with the curated list."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    curated = M._PROVIDER_MODELS["openai-api"]
    # Live catalog: every curated model PLUS a pile of non-agentic junk.
    live = list(curated) + [
        "text-embedding-3-large", "whisper-1", "tts-1", "dall-e-3",
        "gpt-3.5-turbo", "davinci-002", "omni-moderation-latest",
    ]
    with patch.object(M, "fetch_api_models", return_value=live):
        result = M.provider_model_ids("openai-api", force_refresh=True)

    # Only curated models survive, in curated order, no junk.
    assert result == list(curated)
    for m in result:
        assert m in curated


def test_default_openai_endpoint_intersects_account_access(monkeypatch):
    """Curated models the account can't access are dropped (intersection)."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    curated = M._PROVIDER_MODELS["openai-api"]
    # Account only serves the first two curated models.
    live = list(curated[:2]) + ["text-embedding-3-large", "whisper-1"]
    with patch.object(M, "fetch_api_models", return_value=live):
        result = M.provider_model_ids("openai-api", force_refresh=True)

    assert result == list(curated[:2])


def test_astra_is_offered_only_by_successful_account_discovery(monkeypatch):
    """A gated preview may enrich the picker only when this API key lists it."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    with patch.object(M, "fetch_api_models", return_value=["gpt-5.6-sol", "gpt-6-astra"]):
        discovered = M.provider_model_ids("openai-api", force_refresh=True)
    with patch.object(M, "fetch_api_models", return_value=["gpt-5.6-sol"]):
        not_entitled = M.provider_model_ids("openai-api", force_refresh=True)
    with patch.object(M, "fetch_api_models", side_effect=RuntimeError("discovery unavailable")):
        discovery_failed = M.provider_model_ids("openai-api", force_refresh=True)

    assert "gpt-6-astra" in discovered
    assert "gpt-6-astra" not in not_entitled
    assert "gpt-6-astra" not in discovery_failed


def test_openai_probe_marks_http_401_as_explicit_auth_refusal(monkeypatch):
    """401/403 is stronger evidence than a timeout and must survive the probe result."""
    import urllib.error

    err = urllib.error.HTTPError("https://api.openai.com/v1/models", 401, "unauthorized", {}, None)

    def fail_get_json(*args, **kwargs):
        raise err

    monkeypatch.setattr(M, "_get_json", fail_get_json)

    result = M.probe_api_models("sk-fake", "https://api.openai.com/v1")

    assert result["models"] is None
    assert result["auth_refused"] is True


def test_openai_probe_auth_refusal_survives_a_later_empty_200(monkeypatch):
    """An empty masquerade response does not erase stronger 401/403 evidence from the same probe."""
    import urllib.error

    calls = {"count": 0}

    def fake_get_json(url, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise urllib.error.HTTPError(url, 401, "unauthorized", {}, None)
        return {"data": []}

    monkeypatch.setattr(M, "_get_json", fake_get_json)

    result = M.probe_api_models("sk-fake", "https://api.openai.com/v1")

    assert result["models"] == []
    assert result["auth_refused"] is True


def test_probe_result_out_redacts_url_userinfo_and_query(monkeypatch):
    """The caller-visible probe summary cannot copy credentials embedded in endpoint URLs."""
    monkeypatch.setattr(M, "probe_api_models", lambda *args, **kwargs: {
        "models": ["gpt-6-sol"],
        "probed_url": "https://user:pass@example.test/v1/models?key=secret#frag",
        "resolved_base_url": "https://user:pass@example.test/v1?key=secret#frag",
        "suggested_base_url": None,
        "used_fallback": False,
    })
    probe = {}

    rows = M.fetch_api_models(None, "https://user:pass@example.test/v1", probe_result_out=probe)

    assert rows == ["gpt-6-sol"]
    for key in ("probed_url", "resolved_base_url", "suggested_base_url"):
        value = probe.get(key)
        if value is not None:
            assert "user:pass" not in value
            assert "key=secret" not in value
            assert "frag" not in value
    assert probe["probed_url"] == "https://example.test/v1/models"


def test_fetch_api_models_clears_probe_output_before_a_probe_exception(monkeypatch):
    """A caller-visible probe dict cannot leak stale refusal evidence into a later failed probe."""
    def explode(*_args, **_kwargs):
        raise RuntimeError("transport exploded")

    monkeypatch.setattr(M, "probe_api_models", explode)
    probe = {"auth_refused": True, "endpoint": "stale"}

    with pytest.raises(RuntimeError, match="transport exploded"):
        M.fetch_api_models("sk-fake", "https://api.openai.com/v1", probe_result_out=probe)

    assert probe == {}


def test_openai_auth_refusal_reaches_the_curated_fallback_marker(monkeypatch):
    """The OpenAI catalog degrades with a non-secret refusal marker instead of an anonymous failure."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(M, "probe_api_models", lambda *args, **kwargs: {
        "models": None, "probed_url": None, "resolved_base_url": "", "suggested_base_url": None,
        "used_fallback": False, "auth_refused": True,
    })

    rows = M.provider_model_ids("openai-api", force_refresh=True)

    assert rows.catalog_status == "auth_refused"
    assert not hasattr(rows, "api_key")
