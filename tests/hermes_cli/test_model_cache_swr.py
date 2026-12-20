"""Stale-while-revalidate behavior for the model-id disk cache and the
remote model-catalog manifest.

Regression tests for the /model picker stall: when the 1h provider-models
cache TTL (or the catalog manifest TTL) lapsed mid-session, the picker
blocked on 8-9 serial /v1/models round-trips (~2-3s) before rendering.
With SWR, an expired-but-credential-matching entry is served immediately
and refreshed off-thread for the next open.
"""

from __future__ import annotations

import base64
import json
import os
import time
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def _reset_swr_state():
    import hermes_cli.models as models_mod
    with models_mod._swr_refresh_lock:
        models_mod._swr_refresh_inflight.clear()
    yield
    with models_mod._swr_refresh_lock:
        models_mod._swr_refresh_inflight.clear()


class TestProviderModelsSWR:
    def _cache_entry(self, models, age_seconds, fp="fp"):
        return {"fp": fp, "at": time.time() - age_seconds, "models": list(models)}

    def test_fresh_entry_served_without_refresh(self):
        import hermes_cli.models as mod

        cache = {"openrouter": self._cache_entry(["m1"], age_seconds=10)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids") as live:
            out = mod.cached_provider_model_ids("openrouter")
        assert out == ["m1"]
        spawn.assert_not_called()
        live.assert_not_called()

    def test_stale_entry_served_immediately_with_background_refresh(self):
        import hermes_cli.models as mod

        # 2h old — beyond the 1h TTL, within the 7d stale-serve window.
        cache = {"openrouter": self._cache_entry(["m1", "m2"], age_seconds=7200)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids") as live:
            out = mod.cached_provider_model_ids("openrouter")
        assert out == ["m1", "m2"]  # served stale, no blocking
        spawn.assert_called_once_with("openrouter")
        live.assert_not_called()  # the caller thread never hit the network

    def test_too_old_entry_blocks_on_live_fetch(self):
        import hermes_cli.models as mod

        age = mod._PROVIDER_MODELS_STALE_SERVE_MAX + 60
        cache = {"openrouter": self._cache_entry(["ancient"], age_seconds=age)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids", return_value=["fresh"]) as live:
            out = mod.cached_provider_model_ids("openrouter")
        assert out == ["fresh"]
        spawn.assert_not_called()
        live.assert_called_once()

    def test_credential_rotation_still_busts_stale_entry(self):
        import hermes_cli.models as mod

        # Stale entry with a DIFFERENT fingerprint (key rotated) must NOT be
        # served — it reflects the old credentials' catalog.
        cache = {"openrouter": self._cache_entry(["old-key-models"], 7200, fp="old")}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="new"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids", return_value=["new-key-models"]):
            out = mod.cached_provider_model_ids("openrouter")
        assert out == ["new-key-models"]
        spawn.assert_not_called()

    def test_codex_token_rotation_keeps_account_gated_models_for_same_principal(
        self, tmp_path, monkeypatch,
    ):
        import hermes_cli.models as mod

        def jwt(account_id, subject, nonce, exp=None):
            def segment(value):
                raw = json.dumps(value, separators=(",", ":")).encode()
                return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

            claims = {
                "sub": subject,
                "nonce": nonce,
                "https://api.openai.com/auth": {"chatgpt_account_id": account_id},
                **({"exp": exp} if exp is not None else {}),
            }
            return f"{segment({'alg': 'none'})}.{segment(claims)}.sig"

        auth_path = tmp_path / "auth.json"
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HOME", str(tmp_path))

        def write_auth(token, request_count, mtime_ns):
            auth_path.write_text(json.dumps({
                "version": 1,
                "credential_pool": {
                    "openai-codex": [{
                        "id": "primary",
                        "access_token": token,
                        "refresh_token": "refresh",
                        "request_count": request_count,
                    }],
                },
            }), encoding="utf-8")
            os.utime(auth_path, ns=(mtime_ns, mtime_ns))

        def seed(models):
            fp = mod._credential_fingerprint("openai-codex")
            mod._store_cache_entry("openai-codex", mod._cache_entry(fp, models))

        write_auth(jwt("account-a", "user-a", "first"), 0, 1_000_000_000)
        astra_models = ["gpt-6-astra", "gpt-6-astra-900k"]
        seed(astra_models)

        # Routine OAuth rotation and pool counters rewrite auth.json, but the
        # account-scoped catalog is still authoritative for the same principal.
        write_auth(jwt("account-a", "user-a", "rotated"), 12, 2_000_000_000)
        with patch.object(mod, "_spawn_swr_refresh") as spawn:
            assert mod.cached_provider_model_ids("openai-codex", non_blocking=True) == astra_models
        spawn.assert_not_called()

        # Either principal component changing means a different entitlement boundary.
        write_auth(jwt("account-a", "user-b", "new-member"), 0, 3_000_000_000)
        with patch.object(mod, "_spawn_swr_refresh") as spawn:
            assert mod.cached_provider_model_ids("openai-codex", non_blocking=True) == []
        spawn.assert_called_once_with("openai-codex")

        seed(astra_models)
        write_auth(jwt("account-b", "user-b", "new-account"), 0, 4_000_000_000)
        with patch.object(mod, "_spawn_swr_refresh") as spawn:
            assert mod.cached_provider_model_ids("openai-codex", non_blocking=True) == []
        spawn.assert_called_once_with("openai-codex")

        # An expired token only ever yields the static fallback (no Astra); the refresh to a live
        # token for the same principal must bust that row instead of serving it for the whole TTL.
        write_auth(jwt("account-b", "user-b", "stale", exp=time.time() - 60), 0, 5_000_000_000)
        seed(["gpt-5.6-sol"])
        write_auth(jwt("account-b", "user-b", "fresh", exp=time.time() + 3600), 0, 6_000_000_000)
        with patch.object(mod, "_spawn_swr_refresh") as spawn:
            assert mod.cached_provider_model_ids("openai-codex", non_blocking=True) == []
        spawn.assert_called_once_with("openai-codex")

    @pytest.mark.parametrize("fallback,age,expected", [(False, 0, True), (True, 0, False), (False, 2, True)])
    def test_codex_gpt62_cache_requires_verified_discovery(self, monkeypatch, fallback, age, expected):
        """A real same-credential catalog proves entitlement inside the bounded display grace; only a
        curated fallback (no discovery) hides gated models. The stale row is still served while a
        background refresh revalidates it."""
        from hermes_cli import models as mod

        gated = ["gpt-6.2-sol", "openai/gpt-6.2-astra"]
        row = {**self._cache_entry([*gated, "gpt-6-sol"], age), "fallback": fallback}
        monkeypatch.setattr(mod, "_load_provider_models_cache", lambda: {"openai-codex": row})
        monkeypatch.setattr(mod, "_credential_fingerprint", lambda _: "fp")
        monkeypatch.setattr(mod, "_spawn_swr_refresh", lambda _: None)
        monkeypatch.setattr(mod, "provider_model_ids", lambda *a, **kw: [])
        assert mod.cached_provider_model_ids("openai-codex", ttl_seconds=1, non_blocking=True) == (
            row["models"] if expected else ["gpt-6-sol"])
        # A live fetch that degrades to the curated list must not restore gated rows either.
        assert mod.cached_provider_model_ids("openai-codex", force_refresh=True) == ["gpt-6-sol"]

    def test_stale_codex_catalog_keeps_account_models_while_refreshing(self):
        """Regression: a real 1h+ catalog for this exact principal must keep its discovered
        models (gpt-6.3-astra / gpt-6.2-sol / ...) on the stale-serve path instead of collapsing
        to the hardcoded list until the next refresh lands."""
        import hermes_cli.models as mod

        models = ["gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-astra", "gpt-6-sol"]
        cache = {"openai-codex": self._cache_entry(models, age_seconds=7200)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids") as live:
            out = mod.cached_provider_model_ids("openai-codex")
        assert out == models
        adoption = mod._catalog_adoption(out)
        assert adoption["catalog_state"] == "stale"
        assert "catalog_degraded" not in adoption
        spawn.assert_called_once_with("openai-codex")
        live.assert_not_called()

    @pytest.mark.parametrize("age_seconds,keeps_gated", [(23 * 3600, True), (25 * 3600, False)])
    def test_codex_account_grace_is_bounded_to_24h(self, age_seconds, keeps_gated):
        """Verified account-gated rows survive a temporary refresh gap for 24h, not the full 7d SWR window."""
        import hermes_cli.models as mod

        models = ["gpt-6.2-sol", "gpt-6-sol"]
        cache = {"openai-codex": self._cache_entry(models, age_seconds=age_seconds)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh"), \
             patch.object(mod, "provider_model_ids") as live:
            blocking = mod.cached_provider_model_ids("openai-codex")
            non_blocking = mod.cached_provider_model_ids("openai-codex", non_blocking=True)
        expected = models if keeps_gated else ["gpt-6-sol"]
        assert blocking == expected
        assert non_blocking == expected
        adoption = mod._catalog_adoption(blocking)
        assert adoption["catalog_state"] == "stale"
        assert adoption["catalog_age_seconds"] >= age_seconds
        assert ("catalog_degraded" in adoption) == (not keeps_gated)
        live.assert_not_called()

    def test_successful_catalog_supersedes_stale_account_models(self):
        """A successful fresh catalog is authoritative: rows it omits are not resurrected from cache."""
        import hermes_cli.models as mod

        cache = {"openai-codex": self._cache_entry(["gpt-6.2-sol", "gpt-6-sol"], age_seconds=7200)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "provider_model_ids", return_value=["gpt-6-sol"]):
            out = mod.cached_provider_model_ids("openai-codex", force_refresh=True)
        assert out == ["gpt-6-sol"]
        assert cache["openai-codex"]["models"] == ["gpt-6-sol"]

    @pytest.mark.parametrize("age_seconds,keeps_gated", [(23 * 3600, True), (25 * 3600, False)])
    def test_openai_account_grace_is_bounded_to_24h(self, age_seconds, keeps_gated):
        """The OpenAI Astra gate follows the same bounded grace without widening to curated 6.2 rows."""
        import hermes_cli.models as mod

        models = ["gpt-6-astra", "gpt-5.5"]
        cache = {"openai": self._cache_entry(models, age_seconds=age_seconds)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh"), \
             patch.object(mod, "provider_model_ids") as live:
            blocking = mod.cached_provider_model_ids("openai")
            non_blocking = mod.cached_provider_model_ids("openai", non_blocking=True)
        expected = models if keeps_gated else ["gpt-5.5"]
        assert blocking == expected
        assert non_blocking == expected
        live.assert_not_called()

    def test_openai_api_curated_gpt62_astra_is_not_discovery_gated(self):
        """Only the deliberately uncatalogued GPT-6 Astra requires OpenAI account discovery."""
        import hermes_cli.models as mod

        assert mod._model_requires_account_discovery("openai-api", "gpt-6-astra")
        assert not mod._model_requires_account_discovery("openai-api", "gpt-6.2-astra")
        assert not mod._model_requires_account_discovery("openai-api", "gpt-6.3-astra")

    @pytest.mark.parametrize("mode", ["blocking", "force_refresh", "non_blocking"])
    def test_hint_beyond_swr_window_is_unknown_and_degraded_on_every_serving_path(self, mode):
        """A past-window hint may warm the picker, but must not claim ordinary stale-cache freshness."""
        import hermes_cli.models as mod

        age = mod._PROVIDER_MODELS_STALE_SERVE_MAX + 60
        cache = {"openai-codex": self._cache_entry(["gpt-6-sol"], age_seconds=age)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh"), \
             patch.object(mod, "provider_model_ids", return_value=[]):
            if mode == "blocking":
                out = mod.cached_provider_model_ids("openai-codex")
            elif mode == "force_refresh":
                out = mod.cached_provider_model_ids("openai-codex", force_refresh=True)
            else:
                out = mod.cached_provider_model_ids("openai-codex", non_blocking=True)
        assert out == ["gpt-6-sol"]
        assert mod._catalog_adoption(out) == {"catalog_state": "unknown", "catalog_degraded": True}

    def test_chat_filter_preserves_non_secret_catalog_status(self):
        """Dropping generation rows must not anonymize an explicit 401/403 fallback marker."""
        import hermes_cli.models as mod

        rows = mod.CuratedFallbackModels(["gpt-5.5", "image-gen"])
        rows.catalog_status = "auth_refused"
        filtered = mod._chat_catalog_rows(rows)
        assert filtered == ["gpt-5.5"]
        assert isinstance(filtered, mod.CuratedFallbackModels)
        assert filtered.catalog_status == "auth_refused"

    def test_store_cache_entry_drops_a_stale_same_credential_write(self):
        import hermes_cli.models as mod

        current = {"fp": "fp", "at": 200.0, "models": ["newer-row"]}
        cache = {"openai-codex": current}
        stale = {"fp": "fp", "at": 100.0, "models": ["older-row"]}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_save_provider_models_cache") as save:
            mod._store_cache_entry("openai-codex", stale)
        assert cache["openai-codex"] is current
        save.assert_not_called()

    def test_store_cache_entry_never_lets_a_delayed_fallback_replace_a_verified_row(self):
        import hermes_cli.models as mod

        current = {"fp": "fp", "at": 100.0, "models": ["verified-row"]}
        cache = {"openai-codex": current}
        delayed_fallback = {"fp": "fp", "at": 120.0, "models": ["curated-row"], "fallback": True}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_save_provider_models_cache") as save:
            mod._store_cache_entry("openai-codex", delayed_fallback)
        assert cache["openai-codex"] is current
        save.assert_not_called()

    def test_store_cache_entry_preserves_a_later_refusal_marker_across_a_delayed_success_write(self):
        """A success whose probe finished before a 401/403 must not erase that later refusal."""
        import hermes_cli.models as mod

        cache = {"openai-codex": {
            "fp": "fp", "at": 100.0, "models": ["old-catalog"], "auth_refused_at": 150.0,
        }}
        delayed_success = {"fp": "fp", "at": 120.0, "models": ["delayed-catalog"]}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_save_provider_models_cache"):
            mod._store_cache_entry("openai-codex", delayed_success)
        assert cache["openai-codex"]["models"] == ["delayed-catalog"]
        assert cache["openai-codex"]["auth_refused_at"] == 150.0

        cache["openai-codex"] = {
            "fp": "fp", "at": 100.0, "models": ["old-catalog"], "auth_refused_at": 150.0,
        }
        newer_success = {"fp": "fp", "at": 160.0, "models": ["newest-catalog"]}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_save_provider_models_cache"):
            mod._store_cache_entry("openai-codex", newer_success)
        assert cache["openai-codex"]["models"] == ["newest-catalog"]
        assert "auth_refused_at" not in cache["openai-codex"]

    def test_auth_refusal_does_not_apply_to_a_newer_verified_catalog(self):
        import hermes_cli.models as mod

        newer = {"fp": "fp", "at": 200.0, "models": ["verified-row"]}
        assert mod._auth_refusal_cache_entry("fp", newer, at=100.0) is None
        older = {"fp": "fp", "at": 100.0, "models": ["verified-row"]}
        assert mod._auth_refusal_cache_entry("fp", older, at=200.0)["auth_refused_at"] == 200.0

    def test_auth_refusal_merge_does_not_roll_back_a_concurrent_fresh_row(self):
        """A 401/403 annotation updates only the newest same-credential row, never its model list."""
        import hermes_cli.models as mod

        cache = {"openai-codex": self._cache_entry(["older-row"], age_seconds=7200)}

        def concurrent_refusal(*_args, **_kwargs):
            cache["openai-codex"] = mod._cache_entry("fp", ["newer-row"])
            refused = mod.CuratedFallbackModels(["curated-row"])
            refused.catalog_status = "auth_refused"
            return refused

        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "provider_model_ids", side_effect=concurrent_refusal):
            out = mod.cached_provider_model_ids("openai-codex", force_refresh=True)

        assert cache["openai-codex"]["models"] == ["newer-row"]
        assert "auth_refused_at" in cache["openai-codex"]
        assert out == ["newer-row"]

    def test_post_fetch_cache_adoption_uses_the_fetch_completion_time(self, monkeypatch):
        """A probe crossing the TTL boundary must not report the pre-fetch fresh tier or age."""
        import hermes_cli.models as mod

        start = 1_000_000.0
        clock = [start]
        cache = {"openai-codex": {
            "fp": "fp", "at": start - mod._PROVIDER_MODELS_CACHE_TTL + 5,
            "models": ["gpt-6-sol"],
        }}

        def slow_empty_fetch(*_args, **_kwargs):
            clock[0] += 20
            return []

        monkeypatch.setattr(mod.time, "time", lambda: clock[0])
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "provider_model_ids", side_effect=slow_empty_fetch):
            out = mod.cached_provider_model_ids("openai-codex", force_refresh=True)

        adoption = mod._catalog_adoption(out)
        assert adoption["catalog_state"] == "stale"
        assert adoption["catalog_age_seconds"] >= mod._PROVIDER_MODELS_CACHE_TTL + 15

    def test_account_switch_during_live_fetch_suppresses_unattributable_catalog(self):
        """A credential boundary crossing mid-fetch is a cache miss, never a catalog written to the wrong principal."""
        import hermes_cli.models as mod

        with patch.object(mod, "_load_provider_models_cache", return_value={}), \
             patch.object(mod, "_credential_fingerprint", side_effect=["before", "after"]), \
             patch.object(mod, "_store_cache_entry") as store, \
             patch.object(mod, "provider_model_ids", return_value=["gpt-6.2-sol"]):
            out = mod.cached_provider_model_ids("openai-codex")
        assert out == []
        assert mod._catalog_adoption(out) == {"catalog_state": "unknown", "catalog_degraded": True}
        store.assert_not_called()

    def test_codex_auth_refusal_ends_account_grace(self):
        """An explicit 401/403 stops the display grace; a transient catalog failure does not."""
        import hermes_cli.models as mod

        cache = {"openai-codex": self._cache_entry(["gpt-6.2-sol", "gpt-6-sol"], age_seconds=7200)}

        refused = mod.CuratedFallbackModels(["gpt-6-sol"])
        refused.catalog_status = "auth_refused"
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "provider_model_ids", return_value=refused):
            assert mod.cached_provider_model_ids("openai-codex", force_refresh=True) == ["gpt-6-sol"]
        assert "auth_refused_at" in cache["openai-codex"]
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh"):
            assert mod.cached_provider_model_ids("openai-codex", non_blocking=True) == ["gpt-6-sol"]

        cache["openai-codex"].pop("auth_refused_at")
        unavailable = mod.CuratedFallbackModels(["gpt-6-sol"])
        unavailable.catalog_status = "unavailable"
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "provider_model_ids", return_value=unavailable):
            assert mod.cached_provider_model_ids("openai-codex", force_refresh=True) == ["gpt-6-sol"]
        assert "auth_refused_at" not in cache["openai-codex"]
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh"):
            assert mod.cached_provider_model_ids("openai-codex", non_blocking=True) == ["gpt-6.2-sol", "gpt-6-sol"]

    @pytest.mark.parametrize("fp,fallback,expected", [
        ("fp", True, []),              # expired curated placeholder: neither entitlement nor catalog evidence
        ("other", False, []),          # another principal's catalog: not this picker's models
    ])
    def test_unverified_codex_catalog_still_hides_account_models(self, fp, fallback, expected):
        import hermes_cli.models as mod

        gated = ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6-sol"]
        row = {**self._cache_entry(gated, age_seconds=7200, fp=fp), "fallback": fallback}
        with patch.object(mod, "_load_provider_models_cache", return_value={"openai-codex": row}), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids", return_value=[]):
            out = mod.cached_provider_model_ids("openai-codex")
        assert out == expected
        spawn.assert_not_called()

    def test_force_refresh_bypasses_swr(self):
        import hermes_cli.models as mod

        cache = {"openrouter": self._cache_entry(["m1"], age_seconds=7200)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids", return_value=["live"]) as live:
            out = mod.cached_provider_model_ids("openrouter", force_refresh=True)
        assert out == ["live"]
        spawn.assert_not_called()
        live.assert_called_once_with("openrouter", force_refresh=True)

    def test_swr_refresh_dedupes_inflight(self):
        import hermes_cli.models as mod

        started = []

        class FakeThread:
            def __init__(self, target=None, daemon=None, name=None):
                started.append(name)
                self._target = target

            def start(self):
                pass  # never run — keeps the provider marked in-flight

        with patch.object(mod.threading, "Thread", FakeThread):
            mod._spawn_swr_refresh("openrouter")
            mod._spawn_swr_refresh("openrouter")  # deduped
            mod._spawn_swr_refresh("nous")
        assert started == ["model-cache-swr-openrouter", "model-cache-swr-nous"]

    def test_swr_refresh_writes_cache_and_clears_inflight(self):
        import hermes_cli.models as mod

        saved = {}

        def fake_save(data):
            saved.update(data)

        captured = {}

        class InlineThread:
            def __init__(self, target=None, daemon=None, name=None):
                captured["target"] = target

            def start(self):
                captured["target"]()  # run synchronously

        with patch.object(mod.threading, "Thread", InlineThread), \
             patch.object(mod, "provider_model_ids", return_value=["fresh1", "fresh2"]), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_load_provider_models_cache", return_value={}), \
             patch.object(mod, "_save_provider_models_cache", side_effect=fake_save):
            mod._spawn_swr_refresh("openrouter")

        assert saved["openrouter"]["models"] == ["fresh1", "fresh2"]
        assert "openrouter" not in mod._swr_refresh_inflight  # cleared on completion

    def test_swr_auth_refusal_preserves_the_verified_rows_and_writes_only_the_marker(self):
        import hermes_cli.models as mod

        cache = {"openai": self._cache_entry(["verified-row"], age_seconds=7200)}
        refused = mod.CuratedFallbackModels(["curated-row"])
        refused.catalog_status = "auth_refused"
        captured = {}

        class InlineThread:
            def __init__(self, target=None, daemon=None, name=None):
                captured["target"] = target

            def start(self):
                captured["target"]()

        with patch.object(mod.threading, "Thread", InlineThread), \
             patch.object(mod, "provider_model_ids", return_value=refused), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_save_provider_models_cache"):
            mod._spawn_swr_refresh("openai")

        assert cache["openai"]["models"] == ["verified-row"]
        assert "auth_refused_at" in cache["openai"]
        assert "openai" not in mod._swr_refresh_inflight

    def test_swr_refresh_suppresses_write_when_any_credential_changes_mid_fetch(self):
        """The background writer cannot attribute a slow fetch across an account boundary."""
        import hermes_cli.models as mod

        captured = {}

        class InlineThread:
            def __init__(self, target=None, daemon=None, name=None):
                captured["target"] = target

            def start(self):
                captured["target"]()

        with patch.object(mod.threading, "Thread", InlineThread), \
             patch.object(mod, "provider_model_ids", return_value=["gpt-6-astra"]), \
             patch.object(mod, "_credential_fingerprint", side_effect=["before", "after"]), \
             patch.object(mod, "_load_provider_models_cache", return_value={}), \
             patch.object(mod, "_store_cache_entry") as store:
            mod._spawn_swr_refresh("openai")

        store.assert_not_called()
        assert "openai" not in mod._swr_refresh_inflight


class TestCatalogSWR:
    def test_stale_disk_catalog_served_with_background_refresh(self, tmp_path, monkeypatch):
        import hermes_cli.model_catalog as mc

        manifest = {"version": 1, "providers": {"nous": {"models": [{"id": "hermes-4"}]}}}
        monkeypatch.setattr(mc, "_catalog_cache", None)
        monkeypatch.setattr(mc, "_catalog_cache_source_mtime", 0.0)
        with patch.object(mc, "_load_catalog_config", return_value={
                 "enabled": True, "ttl_hours": 1.0, "url": "https://example/cat.json",
                 "providers": {}}), \
             patch.object(mc, "_read_disk_cache", return_value=mc._DiskCopy(manifest, time.time() - 7200, None)), \
             patch.object(mc, "_spawn_catalog_swr_refresh") as spawn, \
             patch.object(mc, "_fetch_manifest_with_fallback") as fetch:
            out = mc.get_catalog()
        assert out == manifest  # stale copy served without blocking
        spawn.assert_called_once()
        fetch.assert_not_called()

    def test_cold_cache_still_blocks_on_fetch(self, monkeypatch):
        import hermes_cli.model_catalog as mc

        manifest = {"version": 1, "providers": {}}
        monkeypatch.setattr(mc, "_catalog_cache", None)
        monkeypatch.setattr(mc, "_catalog_cache_source_mtime", 0.0)
        with patch.object(mc, "_load_catalog_config", return_value={
                 "enabled": True, "ttl_hours": 1.0, "url": "https://example/cat.json",
                 "providers": {}}), \
             patch.object(mc, "_read_disk_cache", return_value=None), \
             patch.object(mc, "_spawn_catalog_swr_refresh") as spawn, \
             patch.object(mc, "_write_disk_cache"), \
             patch.object(mc, "_fetch_manifest_with_fallback",
                          return_value=mc.Changed(body=manifest, etag="", url="https://example/cat.json")) as fetch:
            out = mc.get_catalog()
        assert out == manifest
        fetch.assert_called_once()
        spawn.assert_not_called()


class TestCorruptCacheRowDegradation:
    """A corrupted 'at' in the user-editable provider_models_cache.json must
    degrade cached_provider_model_ids to a cache miss (live fetch), never
    raise through the picker (which has no try/except at its call sites)."""

    @pytest.mark.parametrize("bad_at", ["yesterday", None, True])
    def test_corrupt_at_falls_back_to_live_fetch(self, bad_at):
        import hermes_cli.models as mod

        cache = {"openrouter": {"fp": "fp", "at": bad_at, "models": ["corrupt-row"]}}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "provider_model_ids", return_value=["live-model"]) as live:
            out = mod.cached_provider_model_ids("openrouter")
        assert out == ["live-model"]
        live.assert_called_once()
