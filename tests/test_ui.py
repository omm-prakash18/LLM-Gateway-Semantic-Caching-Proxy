"""The Switchyard web UI is served by the gateway at /ui/."""

from __future__ import annotations

import re

import httpx

from gateway.main import UI_DIR, create_app


async def test_root_redirects_to_the_ui(client):
    r = await client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307)
    assert r.headers["location"] == "/ui/"


async def test_ui_page_is_served_with_security_headers(client):
    r = await client.get("/ui/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "Switchyard" in r.text
    csp = r.headers["content-security-policy"]
    assert "connect-src 'self'" in csp and "script-src 'self'" in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-cache"  # a deploy is never hidden behind a stale cache


async def test_every_local_asset_the_page_references_exists(client):
    html = (await client.get("/ui/")).text
    refs = re.findall(r'(?:src|href)="(assets/[^"]+)"', html)
    assert {"assets/app.css", "assets/app.js", "assets/vendor/three.min.js"} <= set(refs)
    for ref in refs:
        r = await client.get(f"/ui/{ref}")
        assert r.status_code == 200, ref


def test_page_has_no_inline_scripts_or_styles():
    """The CSP allows only same-origin scripts and stylesheets, so inline code would be blocked."""
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    assert re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html) is None
    assert " style=" not in html and "<style" not in html
    assert re.search(r"\son[a-z]+=", html) is None  # no inline event handlers


async def test_ui_can_be_turned_off(settings, registry, config_store, redis):
    app = create_app(settings.model_copy(update={"ui_enabled": False}), registry,
                     config_store=config_store, redis=redis)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        assert (await c.get("/ui/")).status_code == 404
        assert (await c.get("/", follow_redirects=False)).status_code == 404
