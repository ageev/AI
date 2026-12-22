"""deploy/launch.py falls back to stock oMLX when the plugin cannot load.

    python tests/test_launch.py

Pure Python, no MLX: runs launch.py in a subprocess against stub ``omlx_steer``,
``omlx.server`` and ``omlx.cli`` modules. Cases:
  * import of omlx_steer raises        -> omlx.cli still runs, aliases 503
  * install() raises after adding hooks -> hooks removed, omlx.cli runs, aliases 503
  * install() succeeds                  -> no guard, omlx.cli runs
In every case the stock model passes through untouched (request body replayed).
The guard's own answers need the key oMLX asks for (the stub's auth endpoints
answer 401 without an authorization header).
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import starlette

LAUNCH = Path(__file__).resolve().parents[1] / "deploy" / "launch.py"

SERVER = """
from starlette.applications import Starlette

app = Starlette()
"""

CLI = """
import asyncio, json, os, sys
import omlx.server as server


async def downstream(scope, receive, send):
    message = await receive()
    if scope["path"] in ("/v1/models", "/v1/models/status") and not dict(scope["headers"]).get(b"authorization"):
        await send({"type": "http.response.start", "status": 401, "headers": []})
        await send({"type": "http.response.body", "body": b"API key required", "more_body": False})
        return
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": message.get("body", b""), "more_body": False})


KEY = [(b"authorization", b"Bearer k")]


def call(app, method, path, body=b"", headers=KEY):
    out = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        out.append(message)

    asyncio.run(app({"type": "http", "method": method, "path": path, "headers": list(headers)}, receive, send))
    return out[0]["status"], b"".join(m.get("body", b"") for m in out[1:]).decode()


app = downstream
for guard in reversed(server.app.user_middleware):
    app = guard.cls(app, *guard.args, **guard.kwargs)
stock = json.dumps({"model": "deepseek", "messages": []}).encode()
alias = json.dumps({"model": "deepseek-unlocked", "messages": []}).encode()
result = {
    "argv": sys.argv,
    "middleware": [guard.cls.__name__ for guard in server.app.user_middleware],
    "leftover_hooks": [type(f).__name__ for f in sys.meta_path if getattr(f, "_stub_marker", False)],
    "stock": call(app, "POST", "/v1/chat/completions", stock),
    "alias": call(app, "POST", "/v1/chat/completions", alias),
    "alias_decisions": call(app, "POST", "/v1/decisions", alias),
    "alias_model": call(app, "GET", "/v1/models/deepseek-unlocked"),
    "status": call(app, "GET", "/v1/omlx-steer/status"),
    "status_nokey": call(app, "GET", "/v1/omlx-steer/status", headers=[]),
    "alias_nokey": call(app, "POST", "/v1/chat/completions", alias, headers=[]),
}
with open(os.environ["STUB_OUT"], "w") as f:
    json.dump(result, f)
"""

PLUGINS = {
    "import-fails": "raise ImportError('omlx.patches.renamed_module')\n",
    "install-fails": (
        "import sys\n"
        "class Half:\n"
        "    _stub_marker = True\n"
        "    def find_spec(self, *a, **k):\n"
        "        return None\n"
        "def install():\n"
        "    sys.meta_path.insert(0, Half())\n"
        "    raise RuntimeError('layout changed')\n"
    ),
    "ok": "def install():\n    return None\n",
}

fails = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")
    if not ok:
        fails.append(name)


for case, plugin in PLUGINS.items():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "omlx").mkdir()
        (tmp / "omlx" / "__init__.py").write_text("")
        (tmp / "omlx" / "server.py").write_text(SERVER)
        (tmp / "omlx" / "cli.py").write_text(CLI)
        (tmp / "omlx_steer").mkdir()
        (tmp / "omlx_steer" / "__init__.py").write_text(plugin)
        profiles = tmp / "profiles"
        profiles.mkdir()
        (profiles / "deepseek-unlocked.json").write_text(json.dumps({"alias": "deepseek-unlocked"}))
        out = tmp / "result.json"
        path = os.pathsep.join([str(tmp), os.path.dirname(os.path.dirname(starlette.__file__))])
        env = dict(os.environ, PYTHONPATH=path, OMLX_STEER_PROFILES=str(profiles), STUB_OUT=str(out))
        proc = subprocess.run([sys.executable, str(LAUNCH), "serve", "--port", "1"], env=env,
                              capture_output=True, text=True, timeout=60)
        check(f"{case}: launcher exits 0", proc.returncode == 0, proc.stderr[-400:] if proc.returncode else "")
        if not out.exists():
            check(f"{case}: omlx.cli ran", False)
            continue
        res = json.loads(out.read_text())
        # runpy's alter_sys puts the module path into argv[0]
        check(f"{case}: omlx.cli ran with the original args",
              res["argv"][0].endswith("cli.py") and res["argv"][1:] == ["serve", "--port", "1"], res["argv"])
        check(f"{case}: stock request passes through", res["stock"][0] == 200 and "deepseek" in res["stock"][1],
              res["stock"])
        if case == "ok":
            check(f"{case}: no guard", res["middleware"] == [], res["middleware"])
            continue
        check(f"{case}: traceback logged at ERROR", "ERROR" in proc.stderr and "Traceback" in proc.stderr)
        check(f"{case}: half-installed hooks removed", res["leftover_hooks"] == [], res["leftover_hooks"])
        check(f"{case}: alias answers 503", res["alias"][0] == 503 and "omlx-steer failed" in res["alias"][1],
              res["alias"])
        check(f"{case}: alias answers 503 on every JSON endpoint", res["alias_decisions"][0] == 503, res["alias_decisions"])
        check(f"{case}: alias model lookup answers 503", res["alias_model"][0] == 503, res["alias_model"])
        check(f"{case}: status answers 503 with the reason", res["status"][0] == 503 and "launch" in res["status"][1],
              res["status"])
        check(f"{case}: status without a key gets oMLX's 401", res["status_nokey"][0] == 401, res["status_nokey"])
        check(f"{case}: alias without a key gets oMLX's 401", res["alias_nokey"][0] == 401, res["alias_nokey"])

print("RESULT", "OK" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
