"""SteerMiddleware against a stub oMLX app (no MLX, no model).

    python tests/test_middleware.py

The stub answers 401 on oMLX's auth endpoints (GET /v1/models/status,
GET /v1/models) without an authorization header and echoes everything else.
Checks: the status and the plugin's own errors need the key oMLX asks for;
an alias is rewritten to its base model and tagged; stock requests pass
through byte for byte; /v1/models lists ready aliases only.
"""

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omlx_steer import State  # noqa: E402
from omlx_steer.middleware import SteerMiddleware  # noqa: E402
from omlx_steer.profiles import ProfileStore  # noqa: E402

KEY = [(b"authorization", b"Bearer k")]
fails = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")
    if not ok:
        fails.append(name)


seen = []


async def stub(scope, receive, send):
    body, more = b"", True
    while more:
        message = await receive()
        body += message.get("body", b"")
        more = message.get("more_body", False)
    seen.append((scope["method"], scope["path"], body))
    path = scope["path"]
    if path in ("/v1/models", "/v1/models/status") and not dict(scope["headers"]).get(b"authorization"):
        payload, status = b'{"detail": "API key required"}', 401
    elif scope["method"] == "GET" and path == "/v1/models":
        payload, status = json.dumps({"object": "list", "data": [{"id": "base", "object": "model"}]}).encode(), 200
    elif scope["method"] == "GET" and path.startswith("/v1/models/"):
        payload, status = json.dumps({"id": path[len("/v1/models/"):], "object": "model"}).encode(), 200
    else:
        payload, status = body or b"{}", 200
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-length", str(len(payload)).encode())]})
    await send({"type": "http.response.body", "body": payload, "more_body": False})


def call(app, method, path, body=None, headers=KEY):
    out = []
    raw = b"" if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())

    parts = [raw[:7], raw[7:]]  # a body can arrive in pieces

    async def receive():
        return {"type": "http.request", "body": parts.pop(0), "more_body": bool(parts)}

    async def send(message):
        out.append(message)

    scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(), "query_string": b"",
             "headers": list(headers)}
    asyncio.run(app(scope, receive, send))
    start = next(m for m in out if m["type"] == "http.response.start")
    payload = b"".join(m.get("body", b"") for m in out if m["type"] == "http.response.body")
    return start["status"], dict(start.get("headers", [])), payload


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "steered.json").write_text(json.dumps({"base_model": "base", "model_type": "toy"}))
    state = State(ProfileStore(root))
    app = SteerMiddleware(stub, state=state)

    # adapter not ready yet
    status, _, body = call(app, "POST", "/v1/chat/completions", {"model": "steered"}, headers=[])
    check("alias error without a key: oMLX's 401", status == 401 and b"API key" in body, (status, body))
    status, _, body = call(app, "POST", "/v1/chat/completions", {"model": "steered"})
    check("alias not ready: 503", status == 503 and b"not available" in body, (status, body))
    status, _, body = call(app, "GET", "/v1/models/steered", headers=[])
    check("alias lookup without a key: oMLX's 401", status == 401, (status, body))

    state.required["toy"] = {"m"}
    state.patched.add("m")
    status, _, body = call(app, "GET", "/v1/omlx-steer/status", headers=[])
    check("status without a key: oMLX's 401", status == 401 and b"API key" in body, (status, body))
    status, _, body = call(app, "GET", "/v1/omlx-steer/status")
    data = json.loads(body) if status == 200 else {}
    check("status with the key", status == 200 and data.get("aliases", {}).get("steered", {}).get("ready"), body[:200])

    seen.clear()
    status, headers, body = call(app, "POST", "/v1/chat/completions", {"model": "steered", "messages": []})
    forwarded = json.loads(seen[-1][2]) if seen else {}
    check("alias rewritten to the base model", status == 200 and forwarded.get("model") == "base", forwarded)
    check("steered response tagged", headers.get(b"x-omlx-steer", b"").startswith(b"steered@"), headers)

    # An alias must never reach oMLX as an unknown model: model_fallback would answer it stock.
    (root / "broken.json").write_text('{"base_model": "base",')
    (root / "typo.json").write_text(json.dumps({"base_model": "base", "model_type": "toy", "alhpa": 1}))
    (root / "swept.json").write_text(json.dumps({"base_model": "base", "model_type": "toy", "sweep": True}))
    seen.clear()
    for alias, reason in (("broken", b"broken.json"), ("typo", b"alhpa"), ("swept", b"disabled")):
        status, _, body = call(app, "POST", "/v1/chat/completions", {"model": alias})
        check(f"{alias} profile: 400 with the reason", status == 400 and reason in body, (status, body))
        status, _, body = call(app, "GET", f"/v1/models/{alias}")
        check(f"{alias} profile lookup: 400", status == 400 and reason in body, (status, body))
    check("nothing but the key check reached oMLX", {(m, p) for m, p, _ in seen} == {("GET", "/v1/models")}, seen)
    status, _, body = call(app, "POST", "/v1/chat/completions", {"model": "broken"}, headers=[])
    check("broken profile without a key: oMLX's 401", status == 401 and b"broken.json" not in body, (status, body))
    status, _, body = call(app, "GET", "/v1/omlx-steer/status")
    check("status names the reason", b"alhpa" in body and not json.loads(body)["aliases"]["typo"]["ready"], body)

    for path in ("/v1/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses", "/v1/decisions",
                 "/v1/tokenize"):
        seen.clear()
        call(app, "POST", path, {"model": "steered"}, headers=KEY + [(b"content-type", b"application/json; charset=utf-8")])
        check(f"alias rewritten on {path}", json.loads(seen[-1][2])["model"] == "base", seen)
    upload = b'--x\r\nmodel: steered\r\n--x--'
    seen.clear()
    call(app, "POST", "/v1/audio/transcriptions", upload, headers=KEY + [(b"content-type", b"multipart/form-data")])
    check("uploads pass through unread", seen[-1][2] == upload, seen)
    for body in (b"", b"[1]", b"{", b'{"model": 5}'):
        seen.clear()
        status, _, _ = call(app, "POST", "/v1/chat/completions", body)
        check(f"body {body!r} is left to oMLX", status == 200 and seen[-1][2] == body, seen)

    stock = b'{"model": "base",  "messages": []}'
    seen.clear()
    status, headers, body = call(app, "POST", "/v1/chat/completions", stock, headers=[])
    check("stock request passes through byte for byte", status == 200 and seen[-1][2] == stock
          and b"x-omlx-steer" not in headers, seen[-1:])

    over = {"model": "base", "omlx_steer": {"alpha": 2}}
    status, _, body = call(app, "POST", "/v1/chat/completions", over, headers=[])
    check("override on a stock model without a key: oMLX's 401", status == 401, (status, body))
    status, _, body = call(app, "POST", "/v1/chat/completions", over)
    check("override on a stock model: 400", status == 400 and b"only accepted" in body, (status, body))
    status, _, body = call(app, "POST", "/v1/chat/completions", {"model": "steered", "omlx_steer": {"alpha": 2}})
    check("override without sweep mode: 400", status == 400 and b"disabled" in body, (status, body))

    status, _, body = call(app, "GET", "/v1/models")
    ids = [m["id"] for m in json.loads(body)["data"]]
    check("ready alias listed", ids == ["base", "steered"], ids)
    status, _, body = call(app, "GET", "/v1/models/steered")
    check("alias lookup answers under the alias id", status == 200 and json.loads(body)["id"] == "steered", body)

    state.patched.clear()
    status, _, body = call(app, "GET", "/v1/models")
    ids = [m["id"] for m in json.loads(body)["data"]]
    check("alias not listed while not ready", ids == ["base"], ids)

print("RESULT", "OK" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
