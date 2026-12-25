"""QE_API_KEY (server/core/api_key.py): who gets in, who gets a 401. No GPU, no engine, no model files.

  python3 -m pytest -q tests/test_api_key.py
"""
import os
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))

from core.api_key import log_value, require_api_key  # noqa: E402

KEY = "test-key"


def client(key):
    app = FastAPI()
    require_api_key(app, key)

    @app.get("/v1/models")
    def models():
        return {"ok": True}

    @app.get("/health")
    def health():
        return {"ok": True}

    return TestClient(app)


@pytest.mark.parametrize("headers", [{"Authorization": f"Bearer {KEY}"}, {"authorization": f"bearer {KEY}"}, {"x-api-key": KEY}])
def test_right_key(headers):
    assert client(KEY).get("/v1/models", headers=headers).status_code == 200


@pytest.mark.parametrize("headers", [
    {}, {"Authorization": "Bearer wrong"}, {"Authorization": "Bearer"}, {"Authorization": KEY}, {"Authorization": f"Basic {KEY}"},
    {"x-api-key": "wrong"}, {"x-api-key": ""}, {"Authorization": "Bearer clé".encode("latin-1")}])
def test_wrong_key(headers):
    r = client(KEY).get("/v1/models", headers=headers)
    assert r.status_code == 401
    assert r.json()["error"]["type"] == "authentication_error"


def test_health_is_open():
    assert client(KEY).get("/health").status_code == 200


def test_no_key_set():
    assert client("").get("/v1/models").status_code == 200


def test_the_log_has_no_key():
    assert log_value("QE_API_KEY", KEY) == "***"
    assert log_value("QE_API_KEY", "") == "" and log_value("QE_DEVICES", "0,1") == "0,1"
