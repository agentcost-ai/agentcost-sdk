"""Use the same transport implementation as the installed provider SDK."""

import pytest


def anthropic_http():
    client = pytest.importorskip("anthropic._base_client")
    return client.httpx2 if hasattr(client, "httpx2") else client.httpx
