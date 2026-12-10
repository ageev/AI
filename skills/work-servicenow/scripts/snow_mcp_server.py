#!/usr/bin/env python3
"""Minimal ServiceNow MCP server that reuses an existing browser session.

Auth model: this instance accepts the UI session cookie for the REST API only
when accompanied by the CSRF token (X-UserToken / g_ck). Both are read at call
time from a 0600 session file:

    $SNOW_SESSION_FILE  (default ~/.config/snow-mcp/session)
        COOKIE=<full Cookie header value>
        XUSERTOKEN=<g_ck value>

Refresh the file with `update_servicenow_cookie` whenever a call returns 401
(the browser session times out on idle, typically ~30 min). The secret is read
fresh on every call, so a refresh takes effect immediately - no restart needed.
Read-only by design.
"""

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from mcp.server.fastmcp import FastMCP

INSTANCE = os.environ.get("SNOW_INSTANCE", "https://<instance>.service-now.com").rstrip("/")
SESSION_FILE = Path(
    os.environ.get("SNOW_SESSION_FILE", Path.home() / ".config/snow-mcp/session")
)

mcp = FastMCP("servicenow")


def _creds():
    if not SESSION_FILE.exists():
        raise RuntimeError(
            f"No session file at {SESSION_FILE}. In the browser, Copy-as-cURL a "
            "/api/now XHR, then run `update_servicenow_cookie`."
        )
    cookie = token = None
    for line in SESSION_FILE.read_text().splitlines():
        if line.startswith("COOKIE="):
            cookie = line[len("COOKIE="):]
        elif line.startswith("XUSERTOKEN="):
            token = line[len("XUSERTOKEN="):]
    if not cookie or not token:
        raise RuntimeError(
            "Session file is missing COOKIE or XUSERTOKEN - re-run "
            "`update_servicenow_cookie`."
        )
    return cookie, token


def _get(path: str, params: dict):
    cookie, token = _creds()
    url = f"{INSTANCE}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "Cookie": cookie,
            "X-UserToken": token,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        if e.code == 401:
            raise RuntimeError(
                "401 Unauthorized: the browser session/token expired. Copy-as-cURL "
                "a fresh /api/now XHR and run `update_servicenow_cookie`, then retry."
            )
        if e.code == 403:
            raise RuntimeError(
                f"403 Forbidden: authenticated, but your role lacks access here. {body[:300]}"
            )
        raise RuntimeError(f"HTTP {e.code}: {body[:500]}")


@mcp.tool()
def query_table(table: str, query: str = "", fields: str = "", limit: int = 10) -> str:
    """Query a ServiceNow table via the Table API (read-only).

    table:  e.g. 'incident', 'change_request', 'sys_user', 'cmdb_ci'.
    query:  encoded sysparm_query, e.g. 'active=true^priority=1^ORDERBYDESCsys_updated_on'.
    fields: comma-separated field list (sysparm_fields); empty = all fields.
    limit:  max rows (default 10).
    """
    params = {"sysparm_limit": limit, "sysparm_display_value": "true"}
    if query:
        params["sysparm_query"] = query
    if fields:
        params["sysparm_fields"] = fields
    data = _get(f"/api/now/table/{table}", params)
    return json.dumps(data.get("result", []), ensure_ascii=False, indent=2)


@mcp.tool()
def get_record(table: str, sys_id: str, fields: str = "") -> str:
    """Fetch a single record by sys_id from a table (read-only)."""
    params = {"sysparm_display_value": "true"}
    if fields:
        params["sysparm_fields"] = fields
    data = _get(f"/api/now/table/{table}/{sys_id}", params)
    return json.dumps(data.get("result", {}), ensure_ascii=False, indent=2)


@mcp.tool()
def count_records(table: str, query: str = "") -> str:
    """Count records matching a query (aggregate API, read-only)."""
    params = {"sysparm_count": "true"}
    if query:
        params["sysparm_query"] = query
    data = _get(f"/api/now/stats/{table}", params)
    return json.dumps(data.get("result", {}), ensure_ascii=False)


if __name__ == "__main__":
    mcp.run()
