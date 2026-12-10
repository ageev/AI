# <Company> ServiceNow - MCP server + session tool

Local, self-contained tooling for the user's corporate ServiceNow
(`https://<instance>.service-now.com`). SSO governs the browser UI only; the REST API
is reached by reusing the browser session (`Cookie` + `X-UserToken`/`g_ck`).

## Files here

| File | Purpose |
|---|---|
| `snow_mcp_server.py` | Read-only MCP server (`servicenow`). Tools: `query_table`, `get_record`, `count_records`. Registered in `~/.claude.json` as `uv run --with mcp .../snow_mcp_server.py`. |

The refresh tool `update_servicenow_cookie` lives directly in **`~/bin/`** (real
script, on `PATH`) so it is trivially found - it is not kept in this folder.

## The secret

Stored **only** locally at `~/.config/snow-mcp/session` (mode `600`):

```
COOKIE=<full Cookie header value>
XUSERTOKEN=<g_ck value>
```

- Never printed, never committed, never sent anywhere except <Company> itself.
- Read fresh on every call, so a refresh takes effect immediately - no restart.
- Path overridable via `$SNOW_SESSION_FILE` (and instance via `$SNOW_INSTANCE`).

## Refreshing when a call returns 401

The browser session idles out (~30 min). To refresh:

1. Browser DevTools -> **Network** -> **XHR** filter.
2. Reload / open any record so API calls appear.
3. Right-click a request whose URL contains **`/api/now/`** (status **200**, not a
   `*.jsx` asset) -> **Copy -> Copy as cURL (POSIX)**.
4. Terminal: **`update_servicenow_cookie`** (reads the clipboard, extracts the
   two headers, writes the 0600 file, verifies live, prints who you are).

Alternate inputs: `update_servicenow_cookie <file>` or `pbpaste | update_servicenow_cookie`.

## Notes

- OAuth (Authorization Code) is the durable fix and would remove the manual
  refresh, but it needs an admin to register an OAuth API endpoint. Until then
  this session-reuse approach is the working method.
- After moving these files or changing `~/.claude.json`, restart Claude Code once
  so the `servicenow` MCP server reconnects from the new path. Cookie refreshes
  themselves never need a restart.
