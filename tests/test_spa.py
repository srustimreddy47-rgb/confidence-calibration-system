"""The single-image deployment serves the React bundle from FastAPI.

These tests build a fake dist/ so they run without Node, and cover the two
things that actually break in production: deep-link refresh, and path traversal.
"""

import importlib
import os
import tempfile

import pytest


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    dist = root / "web" / "dist" / "assets"
    dist.mkdir(parents=True)
    (root / "web" / "dist" / "index.html").write_text("<!doctype html><title>Calibrate</title>")
    (dist / "index-abc.js").write_text("console.log(1)")
    (root / "web" / "dist" / "robots.txt").write_text("User-agent: *")
    # A file the SPA route must never be able to reach.
    (root / "secret.txt").write_text("do not serve me")

    os.environ["CALIB_DB_URL"] = "sqlite:///" + os.path.join(tempfile.mkdtemp(), "t.db")
    os.environ["CALIB_DATA_DIR"] = tempfile.mkdtemp()
    os.environ["CALIB_WEB_DIST"] = str(root / "web" / "dist")

    from fastapi.testclient import TestClient

    import api.main as main
    import api.store as store

    importlib.reload(store)
    importlib.reload(main)
    try:
        with TestClient(main.app) as c:
            yield c
    finally:
        del os.environ["CALIB_WEB_DIST"]
        importlib.reload(main)


def test_root_serves_the_spa(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Calibrate" in r.text


def test_deep_link_falls_back_to_index(client):
    """A hard refresh on /runs/<id> must not 404."""
    r = client.get("/runs/run_abc123/threshold")
    assert r.status_code == 200
    assert "Calibrate" in r.text


def test_real_static_file_is_served_directly(client):
    assert client.get("/robots.txt").text.startswith("User-agent")


def test_api_routes_still_win(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_unknown_api_route_is_404_not_the_spa(client):
    r = client.get("/api/definitely-not-a-route")
    assert r.status_code == 404
    assert "<!doctype html>" not in r.text.lower()


@pytest.mark.parametrize("path", [
    "../secret.txt",
    "..%2Fsecret.txt",
    "assets/../../secret.txt",
])
def test_path_traversal_cannot_escape_dist(client, path):
    r = client.get(f"/{path}")
    # Either refused, or harmlessly handed back the SPA shell -- never the file.
    assert "do not serve me" not in r.text
