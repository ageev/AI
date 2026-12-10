# Update-ServicenowCookie.ps1 - refresh the ServiceNow API session from a Copy-as-cURL.
#
# Windows port of the macOS `update_servicenow_cookie` (SERVICENOW.md section 5).
# The instance's REST API accepts the browser UI session only with BOTH a full
# Cookie header AND the X-UserToken (g_ck) CSRF token - cookie alone returns 401.
#
# Run it in YOUR OWN terminal after copying a live /api/now/ XHR as cURL:
#   .\Update-ServicenowCookie.ps1              # reads the clipboard (default)
#   .\Update-ServicenowCookie.ps1 -Path c.txt  # reads a file instead
#
# The cookie and token are stored DPAPI-encrypted (this Windows user, this machine
# only) - the Windows analogue of the mode-600 file on macOS. Values are never
# printed, never logged, never passed as arguments.

[CmdletBinding()]
param(
    [string]$Path,
    [string]$Instance = 'https://<instance>.service-now.com'
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$StoreDir  = Join-Path $env:LOCALAPPDATA 'SnowAuto'
$StoreFile = Join-Path $StoreDir 'session.dpapi'

# --- get the cURL text ------------------------------------------------------
if ($Path) {
    if (-not (Test-Path $Path)) { throw "file not found: $Path" }
    $curl = Get-Content $Path -Raw
} else {
    $curl = Get-Clipboard -Raw
    if (-not $curl) { throw 'clipboard is empty - copy the request as cURL first' }
}

# Normalise line continuations: bash uses "\" + newline, cmd.exe uses "^" + newline.
$curl = $curl -replace "\\\r?\n", ' ' -replace "\^\r?\n", ' '

# --- extract headers --------------------------------------------------------
# Both quote styles occur: Chrome/Edge "Copy as cURL (bash)" and Firefox
# POSIX emit single quotes; "Copy as cURL (cmd)" emits double quotes.
$headers = @{}
foreach ($m in [regex]::Matches($curl, "-H\s+'([^']+)'")) {
    $kv = $m.Groups[1].Value -split ':\s*', 2
    if ($kv.Count -eq 2) { $headers[$kv[0].Trim().ToLower()] = $kv[1] }
}
foreach ($m in [regex]::Matches($curl, '-H\s+"((?:[^"\\]|\\.)*)"')) {
    $kv = ($m.Groups[1].Value -replace '\\"', '"') -split ':\s*', 2
    if ($kv.Count -eq 2) { $headers[$kv[0].Trim().ToLower()] = $kv[1] }
}

$cookie = $headers['cookie']
# Some browsers emit the cookie via -b/--cookie instead of a Cookie header.
if (-not $cookie) {
    $m = [regex]::Match($curl, "(?:-b|--cookie)\s+'([^']+)'")
    if (-not $m.Success) { $m = [regex]::Match($curl, '(?:-b|--cookie)\s+"([^"]+)"') }
    if ($m.Success) { $cookie = $m.Groups[1].Value }
}
$token = $headers['x-usertoken']

if (-not $cookie) { throw 'no Cookie found in the cURL text - re-copy a real /api/now/ XHR (not a static asset)' }
if (-not $token)  { throw 'no X-UserToken found - only genuine /api/now/ XHRs carry it; a *.jsx asset will not' }

$url = ''
$m = [regex]::Match($curl, "curl\s+(?:'([^']+)'|`"([^`"]+)`")")
if ($m.Success) { if ($m.Groups[1].Value) { $url = $m.Groups[1].Value } else { $url = $m.Groups[2].Value } }
if ($url -and $url -notmatch '/api/now/') {
    Write-Host "warning: captured URL is not an /api/now/ call - it may not carry a valid session" -ForegroundColor Yellow
}

# --- verify live BEFORE storing ---------------------------------------------
function Invoke-SnowGet {
    param([string]$Uri, [string]$Cookie, [string]$Token)
    $req = [Net.HttpWebRequest]::Create($Uri)
    $req.Method = 'GET'
    $req.Timeout = 60000
    $req.Accept = 'application/json'
    # ServiceNow is external SaaS: it MUST go through the corporate proxy when one
    # is configured (proxy client tunnel). Honour the env proxy explicitly - HttpWebRequest
    # does not read HTTPS_PROXY on its own.
    if ($env:HTTPS_PROXY) { $req.Proxy = New-Object Net.WebProxy($env:HTTPS_PROXY, $true) }
    $req.Headers.Add('Cookie', $Cookie)
    $req.Headers.Add('X-UserToken', $Token)
    try {
        $resp = $req.GetResponse()
        $code = [int]$resp.StatusCode
    } catch [Net.WebException] {
        if (-not $_.Exception.Response) { throw }
        $resp = $_.Exception.Response
        $code = [int]$resp.StatusCode
    }
    $sr = New-Object IO.StreamReader($resp.GetResponseStream())
    try { $body = $sr.ReadToEnd() } finally { $sr.Dispose(); $resp.Dispose() }
    return @{ code = $code; body = $body }
}

$r = Invoke-SnowGet -Uri "$Instance/api/now/ui/user/current_user" -Cookie $cookie -Token $token
if ($r.code -eq 401) { throw 'HTTP 401 - the captured session is already stale or was not a real /api/now/ XHR. Re-capture and retry.' }
if ($r.code -ne 200) { throw "HTTP $($r.code) verifying the session - not stored." }

$who = ''
try {
    $j = $r.body | ConvertFrom-Json
    $who = $j.result.user_name
    if (-not $who) { $who = $j.result.name }
} catch {}

# --- store ------------------------------------------------------------------
if (-not (Test-Path $StoreDir)) { New-Item -ItemType Directory -Path $StoreDir -Force | Out-Null }
$payload = (@{ cookie = $cookie; token = $token; instance = $Instance } | ConvertTo-Json -Compress)
ConvertTo-SecureString $payload -AsPlainText -Force | ConvertFrom-SecureString | Set-Content $StoreFile -Encoding ascii

Write-Host "OK  session verified live as '$who' (HTTP 200), stored DPAPI-encrypted -> $StoreFile" -ForegroundColor Green
Write-Host "cookie length $($cookie.Length), token length $($token.Length)" -ForegroundColor DarkGray
Write-Host "note: ServiceNow sessions idle out in ~30 min - re-run this when a call returns 401." -ForegroundColor DarkGray
