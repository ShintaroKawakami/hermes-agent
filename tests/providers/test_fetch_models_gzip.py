"""fetch_models() must decode a gzip-encoded /models response.

Profiles that put ``Accept-Encoding: gzip`` in ``default_headers`` (the Kimi
profiles do this to dodge Moonshot's brotli SSE bug) get a gzipped body that
urllib hands back verbatim. Parsing that as JSON fails, so model discovery
silently falls back to the stale static catalog — new models such as
``k3.2-flash`` never reached the model picker.
"""

from __future__ import annotations

import gzip
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

from providers.base import ProviderProfile


class _GzipModelsHandler(BaseHTTPRequestHandler):
    """Serves /models gzipped, as Kimi's catalog endpoint does."""

    def do_GET(self):
        body = gzip.compress(json.dumps({"data": [{"id": "gzip-model"}]}).encode())
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass  # suppress noise


def test_fetch_models_decodes_gzipped_response():
    server = HTTPServer(("127.0.0.1", 0), _GzipModelsHandler)
    port = server.server_address[1]
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        profile = ProviderProfile(
            name="test",
            base_url="http://127.0.0.1:1",
            default_headers={"Accept-Encoding": "gzip"},
        )
        result = profile.fetch_models(
            api_key="test-key",
            base_url=f"http://127.0.0.1:{port}",
        )
    finally:
        server.shutdown()
    assert result == ["gzip-model"]
