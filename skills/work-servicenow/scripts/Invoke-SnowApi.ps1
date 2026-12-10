# Invoke-SnowApi.ps1 - READ-ONLY ServiceNow REST client for Windows.
#
# Windows port of the read-only snow_mcp_server.py (SERVICENOW.md sections 6-8).
# Uses the DPAPI-stored session; the cookie and CSRF token are never printed or logged.
# On HTTP 401 it renews the session itself via Get-SnowSessionFromChrome.ps1 (Chrome
# automation profile + Entra SSO) and retries once - no clipboard, no Copy-as-cURL.
# Suppress that with -NoAutoRefresh.
#
# READ-ONLY BY DESIGN: GET only. Ticket creation is a separate, explicitly
# authorized step (SERVICENOW.md section 9) and does not belong in this client.
#
#   # table query
#   .\Invoke-SnowApi.ps1 -Table sc_req_item -Query "number=<RITM>" `
#       -Fields "number,state,assigned_to" -DisplayValue true
#
#   # arbitrary read path
#   .\Invoke-SnowApi.ps1 -Path /api/now/ui/user/current_user
#
#   # count only
#   .\Invoke-SnowApi.ps1 -Table sc_task -Query "active=true" -Count

[CmdletBinding()]
param(
    [string]$Table,
    [string]$Query,
    [string]$Fields,
    [ValidateSet('false','true','all')][string]$DisplayValue = 'all',
    [int]$Limit = 100,
    [switch]$Count,
    [string]$Path,
    [string]$OutFile,
    [switch]$Raw,
    [int]$TimeoutSec = 120,
    [switch]$NoAutoRefresh   # do not mint a new session from Chrome on 401
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$StoreFile = Join-Path $env:LOCALAPPDATA 'SnowAuto\session.dpapi'

function Get-SnowSession {
    if (-not (Test-Path $StoreFile)) {
        throw "No stored ServiceNow session. Run: C:\<tool-root>\scripts\Get-SnowSessionFromChrome.ps1 (-Login the first time)"
    }
    $sec = Get-Content $StoreFile | ConvertTo-SecureString
    $b = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
    try { $json = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($b) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b) }
    return ($json | ConvertFrom-Json)
}

function Update-SnowSessionFromChrome {
    # Mints a fresh session out of the SSO'd Chrome automation profile. Runs in its
    # own process; the cookie/token go straight into the DPAPI store, never here.
    $refresh = Join-Path $PSScriptRoot 'Get-SnowSessionFromChrome.ps1'
    if (-not (Test-Path $refresh)) { return $false }
    Write-Host 'HTTP 401 - minting a fresh ServiceNow session from Chrome...' -ForegroundColor DarkGray
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $refresh | Out-Null
    return ($LASTEXITCODE -eq 0)
}

if (-not $Path) {
    if (-not $Table) { throw 'supply either -Table or -Path' }
    $base = if ($Count) { "/api/now/stats/$Table" } else { "/api/now/table/$Table" }
    $qs = New-Object 'System.Collections.Generic.List[string]'
    if ($Query)  { $qs.Add("sysparm_query=$([Uri]::EscapeDataString($Query))") }
    if ($Count) {
        $qs.Add('sysparm_count=true')
    } else {
        if ($Fields) { $qs.Add("sysparm_fields=$([Uri]::EscapeDataString($Fields))") }
        $qs.Add("sysparm_display_value=$DisplayValue")
        $qs.Add("sysparm_limit=$Limit")
    }
    $Path = $base + '?' + ($qs -join '&')
}

function Invoke-SnowGet {
    param([string]$RelPath, [int]$Sec)
    $s = Get-SnowSession
    $req = [Net.HttpWebRequest]::Create($s.instance + $RelPath)
    $req.Method  = 'GET'                       # read-only: never anything else
    $req.Accept  = 'application/json'
    $req.Timeout = $Sec * 1000
    $req.ReadWriteTimeout = $Sec * 1000
    if ($env:HTTPS_PROXY) { $req.Proxy = New-Object Net.WebProxy($env:HTTPS_PROXY, $true) }
    $req.Headers.Add('Cookie', $s.cookie)
    $req.Headers.Add('X-UserToken', $s.token)
    $s = $null

    try { $resp = $req.GetResponse(); $code = [int]$resp.StatusCode }
    catch [Net.WebException] {
        if (-not $_.Exception.Response) { throw }
        $resp = $_.Exception.Response; $code = [int]$resp.StatusCode
    }
    $sr = New-Object IO.StreamReader($resp.GetResponseStream())
    try { $b = $sr.ReadToEnd() } finally { $sr.Dispose(); $resp.Dispose() }
    [GC]::Collect()
    return @{ code = $code; body = $b }
}

$r = Invoke-SnowGet -RelPath $Path -Sec $TimeoutSec

# Session idled out (~30 min)? Mint a new one from Chrome/SSO and retry once.
if ($r.code -eq 401 -and -not $NoAutoRefresh) {
    if (Update-SnowSessionFromChrome) { $r = Invoke-SnowGet -RelPath $Path -Sec $TimeoutSec }
}
$code = $r.code
$body = $r.body

if ($code -eq 401) {
    throw 'HTTP 401 - ServiceNow session expired and could not be renewed from Chrome. Run: C:\<tool-root>\scripts\Get-SnowSessionFromChrome.ps1 -Login'
}
if ($code -eq 403) {
    throw "HTTP 403 - authenticated, but this account/role cannot read that table. Not an auth problem."
}
if ($code -ne 200) { throw "HTTP $code : $($body.Substring(0, [Math]::Min(300, $body.Length)))" }

if ($OutFile) {
    $dir = Split-Path $OutFile -Parent
    if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    Set-Content -Path $OutFile -Value $body -Encoding utf8
    Write-Host "HTTP 200, $($body.Length) bytes -> $OutFile"
} elseif ($Raw) {
    $body
} else {
    $body | ConvertFrom-Json | ConvertTo-Json -Depth 12
}
