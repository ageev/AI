---
name: work-servicenow
description: "Use when a task needs ServiceNow: read incidents, requests, changes and SCTASKs, find records by query, download attachments, or - with explicit confirmation - add comments and raise catalog requests. Reuses an existing Chrome/Entra SSO session for the REST API, so no local password and no service account."
version: 1.0.0
platforms: [linux, darwin, win32]
metadata:
  hermes:
    tags: [servicenow, snow, itsm, rest-api, session-reuse, mcp, tickets]
    related_skills: [work-achievement-log, confidential-data-handling]
---

# ServiceNow - reading and writing tickets through a browser session

Load this file to operate the user's corporate ServiceNow. It is a self-contained
playbook: auth model, files, refresh procedure, ready-to-run snippets, data-model
cheat sheet, and write/guardrail rules.

---

## 1. Instance & identity

- **Instance:** `https://<instance>.service-now.com` (Next Experience / Polaris UI)
- **SSO:** Microsoft Azure AD (Entra). Interactive login is SSO-only.
- **User:** `<user-id>`, sys_id `<user-sys-id>`
- Company is regulated business (<Company>). Treat all access as production.

## 2. Auth model (the critical finding)

SSO governs the **browser UI**, not the REST API - the API authenticates separately.

- **Basic auth → 401.** Federated SSO accounts have no usable local password. Do not retry (lockout risk).
- **OAuth = the durable fix, but DEFERRED.** Needs an admin to register an OAuth API endpoint (Application Registry → "Create an OAuth API endpoint for external clients"). When that exists, switch to OAuth Authorization Code (SSO-native, self-refreshing) and most of this file becomes obsolete.
- **Working method = browser session reuse.** The REST API accepts the UI session **only with BOTH** headers:
  - `Cookie:` (full cookie header, incl. HttpOnly + load-balancer affinity cookies)
  - `X-UserToken:` (the `g_ck` CSRF token)
  - Cookie alone → `401 "User Not Authenticated"`. This is non-negotiable on this instance.

## 3. Files & layout

All SNOW tooling lives under `~/Claude/MCP/<Company>/SERVICENOW/`.

| Path | Purpose |
|---|---|
| `MCP/<Company>/SERVICENOW/snow_mcp_server.py` | Read-only MCP server (FastMCP). Tools: `query_table`, `get_record`, `count_records`. |
| `~/bin/update_servicenow_cookie` | Session refresh from a Copy-as-cURL (clipboard by default). Real script, lives in `~/bin` on PATH. |
| `MCP/<Company>/SERVICENOW/README.md` | Short operational readme for the folder. |
| `~/.config/snow-mcp/session` | Session creds, **chmod 600**. Two lines: `COOKIE=...` and `XUSERTOKEN=...`. Local plaintext store - never copy into chat/repo. |

MCP server registered in **user scope** (`~/.claude.json`) as `servicenow`:
`uv run --with mcp ~/Claude/MCP/<Company>/SERVICENOW/snow_mcp_server.py`.
(The old `/Users/<user>/Claude/snow_refresh.sh` and top-level `snow_mcp_server.py` were retired 2026-07-15.)

## 4. Two ways to talk to SNOW

1. **MCP tools** (`servicenow:query_table`, etc.) - available only if Claude Code reconnected after the server was registered. Prefer these in a fresh chat if present.
2. **Direct curl/python via the session file** - always works, identical recipe under the hood. Use this for anything the read-only tools don't cover (CSV export, joins, writes). Snippets below.

## 3a. Windows tooling (this workstation - the live setup)

| Path | Purpose |
|---|---|
| `C:\<tool-root>\scripts\Get-SnowSessionFromChrome.ps1` | **Primary session source.** Mints a session out of Chrome/Entra SSO over CDP. `-Login` (one-time, visible window, human does SSO), no args = unattended refresh, `-SelfTest` = plumbing check. |
| `C:\<tool-root>\scripts\Invoke-SnowApi.ps1` | Read-only REST client (GET only). **Self-heals on 401** by calling the script above and retrying once; `-NoAutoRefresh` disables that. |
| `C:\<tool-root>\scripts\Get-SnowAttachment.ps1` | Read-only, binary-safe download of one attachment (`-SysId`, `-OutFile`). Use it for xlsx/pdf/png: `Invoke-SnowApi.ps1` decodes replies as text and corrupts binary files (BOM, re-encoded bytes; found 2026-12-02). |
| `C:\<tool-root>\scripts\Update-ServicenowCookie.ps1` | Manual fallback: parses a Copy-as-cURL from the clipboard. |
| `C:\<tool-root>\scripts\Add-SnowComment.ps1`, `New-SnowCatalogRequest.ps1` | Writes - explicit authorization only (§9). |
| `%LOCALAPPDATA%\SnowAuto\session.dpapi` | Cookie + `X-UserToken`, DPAPI-encrypted (this user + this machine only). Never read it, never print it. |
| `%LOCALAPPDATA%\SnowAuto\chrome-profile` | Dedicated Chrome automation profile - holds the Entra/SNOW session only. Outside `C:\<tool-root>`, so it is **never** synced to the share. |
| `C:\<tool-root>\bin\refresh-snow-session.cmd` | PATH shim for the refresh script. |

## 5. Refresh the session (Windows - automated, no human step)

The SNOW session idles out (~30 min); the **Entra** session in the automation profile
lives much longer, so a refresh is just a silent SSO round trip:

```
powershell -NoProfile -ExecutionPolicy Bypass -File C:\<tool-root>\scripts\Get-SnowSessionFromChrome.ps1
```

Claude may run this unprompted - it is read-only against SNOW and touches nothing else.
`Invoke-SnowApi.ps1` already does it automatically on 401. How it works:

1. Launches Chrome **headless** on the dedicated profile with `--remote-debugging-port=0`
   (a non-default `--user-data-dir` is mandatory: Chrome 136+ ignores the debug port on the
   default profile). The user's everyday Chrome is never opened, read, or touched.
2. Navigates to `/now/nav/ui`; Entra re-establishes the SNOW session via redirects.
3. Sniffs the first real `/api/now/` XHR over CDP and takes the **exact same pair** the manual
   Copy-as-cURL gives: full `Cookie` header (HttpOnly + LB affinity cookies included, from
   `Network.requestWillBeSentExtraInfo`) plus `X-UserToken` (from `Network.requestWillBeSent`).
   Fallback: `Network.getCookies` + `window.g_ck`.
4. Verifies live against `/api/now/ui/user/current_user`, then writes the DPAPI store. Prints
   only the account name and value *lengths*.
5. Exit codes: `0` stored, `2` profile not signed in (run `-Login` once), `1` error.
   If headless comes back empty it retries once in a visible window before failing.

**One-time (and after any Entra re-consent / profile reset)** - the human does this, Claude never
types credentials: `refresh-snow-session -Login`, sign in in the window that opens, tick
"stay signed in". Never type the password into chat.

Deliberately NOT done: decrypting Chrome's on-disk cookie DB (that is the infostealer
technique <endpoint-security> flags, and Chrome 127+ app-bound encryption blocks it), and reading any
cookie through the Claude-in-Chrome extension (HttpOnly cookies are invisible to it, and
anything it returns would land in AI context - both disqualifying).

Residual risk to accept knowingly: the automation profile stores a long-lived Entra session for
`<user-id>`, protected by Windows ACLs + Chrome app-bound encryption - i.e. the same exposure as
any normal Chrome profile on this machine. Delete `%LOCALAPPDATA%\SnowAuto` to revoke locally.

## 5b. Manual fallback (macOS-era flow, still valid)

If Chrome capture is blocked (policy change, profile wiped, SSO re-consent loop), the **user** can
still hand over a session by hand:

1. Browser → DevTools (`F12` on Windows, `Cmd+Opt+I` on macOS) → **Network** → **XHR** filter.
2. Do something live in SNOW (open a list/record, or reload) so API calls appear.
3. Pick a request whose URL contains **`/api/now/`**, status **200** (NOT a static `*.jsx`).
4. Right-click → **Copy → Copy as cURL** (any flavour - the parser handles bash/POSIX/cmd quoting).
5. Terminal: **`update-servicenow-token`** (Windows) / `update_servicenow_cookie` (macOS)
   → reads the clipboard, extracts `Cookie` + `X-UserToken`, verifies live, writes the
   encrypted session store, and prints `OK ... verified live as <name> (HTTP 200)`.
   - Alternate input: `update-servicenow-token -Path c.txt`.
   - On `HTTP 401`/error it says why (stale capture or static asset) - re-capture a fresh `/api/now` XHR.

The tool never prints the secret and never sends it anywhere but <Company>; the refresh
takes effect immediately (the MCP server re-reads the file on the next call - no restart).

Why an XHR and not the page: only real API XHRs carry the `X-UserToken` header; static assets (`*.jsx`) return 200 to anyone and have no token, so they look like they "work" but auth nothing.

## 6. Reusable Python preamble (adapt for any task)

Reads creds from the session file (never as args), exposes a `get()` and field helpers.
For writes, add the same headers to a `POST` (see section 9).

```python
import json, urllib.parse, urllib.request, urllib.error
from pathlib import Path

SF = Path.home() / ".config/snow-mcp/session"
BASE = "https://<instance>.service-now.com"
SID = "<user-sys-id>"   # <user-id>

_c = _t = None
for ln in SF.read_text().splitlines():
    if ln.startswith("COOKIE="):     _c = ln[7:]
    elif ln.startswith("XUSERTOKEN="): _t = ln[11:]

def get(path, params=None):
    url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, headers={
        "Accept": "application/json", "Cookie": _c, "X-UserToken": _t})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {"_body": e.read().decode("utf-8", "replace")[:300]}

# field unpackers (reference/date fields are dicts under display_value=true/all)
def val(v): return v.get("value","")          if isinstance(v, dict) else (v or "")  # raw (sortable dates, sys_ids)
def dv(v):  return (v.get("display_value") or v.get("value") or "") if isinstance(v, dict) else (v or "")  # readable
```

If `get()` returns 401 → session expired → run the refresh in section 5, then retry.

## 7. Query recipes (read)

**Who am I / session check:**
```python
s, me = get("/api/now/ui/user/current_user")   # 200 => session OK
```

**List my Requests (REQ) since a date** - but note REQ.short_description is usually EMPTY; the real content is on the items (RITM). Prefer the RITM query below.
```python
q = f"opened_by={SID}^opened_at>=2025-07-01 00:00:00^ORDERBYDESCopened_at"
s, j = get("/api/now/table/sc_request", {
    "sysparm_query": q, "sysparm_display_value": "true", "sysparm_limit": "500",
    "sysparm_fields": "number,opened_at,request_state,stage,short_description"})
```

**List the actual things I requested (RITM, with item names)** - the useful one:
```python
q = f"request.opened_by={SID}^opened_at>=2025-07-01 00:00:00^ORDERBYDESCopened_at"
s, j = get("/api/now/table/sc_req_item", {
    "sysparm_query": q, "sysparm_display_value": "all", "sysparm_limit": "1000",
    "sysparm_fields": "request.number,number,opened_at,stage,cat_item,short_description"})
# row -> dv(r["request.number"]), dv(r["number"]), val(r["opened_at"]), dv(r["stage"]),
#        dv(r["cat_item"]) (item name), dv(r["short_description"])
```

**Count without pulling rows:**
```python
s, j = get("/api/now/stats/sc_req_item", {"sysparm_query": q, "sysparm_count": "true"})
count = j["result"]["stats"]["count"]
```

**Export to CSV** (artifacts go directly under `/Users/<user>/Claude/`, per user pref; use `utf-8-sig` so Excel reads non-ASCII text correctly):
```python
import csv
with open("/Users/<user>/Claude/servicenow_export.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["REQ","RITM","Opened","Stage","Item","Description"])
    for r in j["result"]:
        w.writerow([dv(r["request.number"]), dv(r["number"]), val(r["opened_at"]),
                    dv(r["stage"]), dv(r["cat_item"]),
                    dv(r["short_description"]).strip().replace("\n"," ")])
```

## 8. Data-model cheat sheet

- **Catalog request:** `sc_request` (REQ number) is the envelope; `sc_req_item` (RITM) are the line items - item name is `cat_item`, description on the RITM. One REQ can have many RITMs.
- **"Requests I made":** `opened_by=<sid>` on sc_request, or `request.opened_by=<sid>` on sc_req_item. (`requested_for` = beneficiary, may differ.)
- Other common tables: `incident` (INC), `change_request` (CHG), `sc_task` (SCTASK, fulfillment), `cmdb_ci`, `sys_user`, `sys_user_group`.
- **Encoded query (`sysparm_query`)** operators: `^` = AND, `^OR` = OR, `^ORDERBYDESCfield`, `field>=2025-07-01 00:00:00` (literal datetime works), `field=javascript:gs.getUserID()` (current user; resolve sys_id explicitly when possible - some instances filter `javascript:` queries to zero rows silently).
- **`sysparm_display_value`:** `false` (default) = raw values, references as `{value, link}`; `true` = readable, dates formatted (NOT sortable); `all` = both - best for export (sortable date via `val`, readable name via `dv`).
- Pull only needed columns with `sysparm_fields` (faster, less data). Default `sysparm_limit` is 10 - set it high or you silently truncate.

## 9. Creating records (WRITE) - allowed only with explicit confirmation

Server is read-only **by design** (regulated context). Writes are feasible but gated.

- **Auth:** same `Cookie` + `X-UserToken`; POST also strictly needs `X-UserToken` (have it). Acts as <user-id>, so anything the user can do in the UI is permitted.
- **Right way to create a catalog Request:** the Service Catalog API (`sn_sc`), NOT a raw `POST /api/now/table/sc_request` (that makes an orphan record with no workflow/approvals/variables):
  - `GET /api/sn_sc/servicecatalog/items/{item_sys_id}` → variable schema (names, mandatory, references).
  - `POST /api/sn_sc/servicecatalog/items/{item_sys_id}/order_now` body `{"sysparm_quantity":"1","variables":{...}}`, or `add_to_cart` → `cart/submit_order` for a pre-submit checkpoint.
  - Find the item: read a prior RITM's `cat_item` sys_id; reuse prior variable values from its variable editor (`sc_item_option` via `sc_item_option_mtom`).
- **Mandatory procedure for any write:**
  1. Read the item's variable schema first (don't guess fields).
  2. Assemble the exact payload and **show it to the user**.
  3. Submit ONLY on explicit "go". Never fire a production ticket silently.
  4. Report the created REQ/RITM number and verify it back via a read.
- Add writes as a separate guarded tool (`order_catalog_item` with `dry_run`), not sprinkled across the read tools.
- **Field notes from the first successful API-created ticket (<REQ>/<RITM>, 2026-07-15):**
  - `order_now` on this instance returns only `{"cart_id": ...}` - it stages the cart instead of submitting. Follow up with `POST /api/sn_sc/servicecatalog/cart/submit_order` (empty body) to get `request_number`/`request_id`; find the RITM via `sc_req_item?request=<request_id>` (may take a couple of seconds to appear).
  - **Attachment-type variables cannot be populated after submit:** direct `PATCH sc_item_option/<sys_id>` -> `403` (ACL); `PATCH sc_req_item` with `{"variables.<name>": ...}` -> `200` but silently ignored. Uploading the file to `table_name=ZZ_YYsc_req_item&table_sys_id=<RITM>` works (201) but stays invisible while the variable value is empty.
  - **Working recipe for "ticket with attached file": attach normally** - `POST /api/now/attachment/file?table_name=sc_req_item&table_sys_id=<RITM sys_id>` - the file shows in the RITM's attachment list, which is what fulfillers read. The UI-native way (file inside the attachment variable) is only achievable at order time via the UI cart.

## 10. Guardrails & gotchas

- **Secrets:** cookie/token live only in `~/.config/snow-mcp/session` (0600). Never echo them to chat, shell history, or any repo. When testing creds, pass via `-H @file` or read inside python - not on the command line.
- **Don't print bulk record bodies** to chat needlessly; the user's own data is fine to fetch and summarize, but suppress response bodies (`-o /dev/null`) when you only need a status code.
- **401** = expired session → refresh (section 5). **403** = authenticated but role/ACL lacks access to that table → not an auth problem. **200 with 0 rows** = check the query (esp. a `javascript:` clause being filtered, or a wrong date format).
- **On Windows the refresh is automated** (§5): no human step unless the automation profile
  loses its Entra session (exit code 2 → `refresh-snow-session -Login`). On the Mac the browser
  in use could not be driven - hence the old manual flow in §5b.
- This is still a **stopgap**. Nudge toward OAuth when practical: a registered OAuth API endpoint
  removes the browser from the loop entirely and survives session idle-out natively.

Tracking recipes:
```python
# SCTASKs for our RITMs (watch state + assigned_to)
s, j = get("/api/now/table/sc_task", {
    "sysparm_query": "request_item.numberIN<RITM>,<RITM>,<RITM>",
    "sysparm_fields": "number,request_item.number,state,assigned_to,assignment_group",
    "sysparm_display_value": "true", "sysparm_limit": "20"})

# work notes + comments of a task -> harvest CHG numbers with regex CHG\d+
# NOTE: sys_journal_field is ACL-blocked on this instance (returns empty). Read the journal
# fields directly off the task instead - with display_value=true they render as full history:
s, j = get("/api/now/table/sc_task", {
    "sysparm_query": "number=<SCTASK>",
    "sysparm_fields": "number,state,u_on_hold_reason,work_notes,comments",
    "sysparm_display_value": "true"})

# change status once the CHG number is known
s, j = get("/api/now/table/change_request", {
    "sysparm_query": "number=<CHG>",
    "sysparm_fields": "number,state,approval,assigned_to,short_description,start_date,end_date",
    "sysparm_display_value": "true"})
```

## 11. Quick start in a fresh chat

1. Read this file.
2. Windows: `Invoke-SnowApi.ps1 -Path /api/now/ui/user/current_user` - it renews the session by
   itself if needed. macOS: section 6 preamble + the same `get()`.
3. Only if that returns exit code 2 / "could not be renewed" → ask the user for one
   `refresh-snow-session -Login` (or fall back to §5b). Never ask for a pasted cookie first.
4. Do the task with section 7 recipes (read) or section 9 (write, with confirmation).
