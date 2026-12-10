# work-servicenow

How to work with ServiceNow from an agent when the instance is behind federated SSO and there is no
service account, no local password and no API token you are allowed to create. The trick is to
borrow the session the human already has: mint a cookie plus the `X-UserToken` CSRF token out of a
logged-in browser over CDP, keep it in a local store, and drive the REST API with it.

`SKILL.md` is the playbook: auth model, session refresh (unattended and manual), a reusable Python
preamble, query recipes for incidents / requests / changes / SCTASKs, the data-model cheat sheet,
the guardrails, and the write path with its confirmation rule.

## Layout

| Path | What it is |
|---|---|
| `SKILL.md` | the playbook |
| `references/mcp-server.md` | short operational readme for the read-only MCP server |
| `scripts/snow_mcp_server.py` | read-only MCP server (FastMCP): `query_table`, `get_record`, `count_records` |
| `scripts/Get-SnowSessionFromChrome.ps1` | primary session source - mints a session from Chrome/Entra SSO over CDP |
| `scripts/Invoke-SnowApi.ps1` | read-only REST client (GET only), self-heals on 401 |
| `scripts/Get-SnowAttachment.ps1` | binary-safe attachment download |
| `scripts/Update-ServicenowCookie.ps1` | manual fallback: parses a Copy-as-cURL from the clipboard |
| `scripts/refresh-snow-session.cmd`, `scripts/update-servicenow-token.cmd` | PATH shims for the two refresh scripts |
| `scripts/write/*.ps1` | write path: comment, attachment, catalog request, incident, and a worked rule-removal example |

Every write script previews by default and needs an explicit `-Submit`.

## Safety

No credential lives in this folder. The session goes to a DPAPI store on Windows (user +
machine, encrypted) or a `chmod 600` file on macOS; both are referenced by path only. The MCP
server is read-only by construction.

Adapt before use: instance hostname, the site vocabulary, catalog item and assignment group
sys_ids are placeholders such as `<instance>`, `<catalog-item-sys-id>`, `<assignment-group-1>`.
