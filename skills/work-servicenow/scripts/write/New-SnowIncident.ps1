# New-SnowIncident.ps1 - create a ServiceNow incident from a JSON payload file.
#
# A WRITE tool. The default is a dry run: it prints the resolved payload and sends nothing.
# Pass -Submit to create the incident. Never use -Submit without <user>'s explicit go in the
# current conversation (SERVICENOW.md section 9).
#
# The payload is a plain JSON object of incident field -> value. Use sys_ids for reference
# fields (see SERVICENOW.md section 8). Keep the payload in a file, not on the command line.
# A file keeps the multi-line description exactly as it was reviewed.
#
# On HTTP 401 the script renews the session with Get-SnowSessionFromChrome.ps1 and retries
# once, the same as Invoke-SnowApi.ps1. Use -NoAutoRefresh to stop that.
# After a successful create it reads the record back and prints the stored field values.
#
#   .\New-SnowIncident.ps1 -PayloadFile C:\<tool-root>\incidents\INC_draft.json           # preview
#   .\New-SnowIncident.ps1 -PayloadFile C:\<tool-root>\incidents\INC_draft.json -Submit   # create

[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$PayloadFile,
    [switch]$Submit,
    [switch]$NoAutoRefresh,   # do not mint a new session from Chrome on 401
    [switch]$NoVerify,        # skip the read-back after a successful create
    [int]$TimeoutSec = 120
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
    # Mints a fresh session from the SSO'd Chrome automation profile. It runs in its own
    # process. The cookie and the token go straight into the DPAPI store, never into here.
    $refresh = Join-Path $PSScriptRoot 'Get-SnowSessionFromChrome.ps1'
    if (-not (Test-Path $refresh)) { return $false }
    Write-Host 'HTTP 401 - minting a fresh ServiceNow session from Chrome...' -ForegroundColor DarkGray
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $refresh | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Invoke-SnowPost {
    param([string]$Body, [int]$Sec)
    # Read the session on every attempt. A refresh replaces the store, so a cached copy is stale.
    $s = Get-SnowSession
    $req = [Net.HttpWebRequest]::Create("$($s.instance)/api/now/table/incident")
    $req.Method  = 'POST'
    $req.Accept  = 'application/json'
    $req.ContentType = 'application/json'
    $req.Timeout = $Sec * 1000
    $req.ReadWriteTimeout = $Sec * 1000
    if ($env:HTTPS_PROXY) { $req.Proxy = New-Object Net.WebProxy($env:HTTPS_PROXY, $true) }
    $req.Headers.Add('Cookie', $s.cookie)
    $req.Headers.Add('X-UserToken', $s.token)
    $s = $null

    $bytes = [Text.Encoding]::UTF8.GetBytes($Body)
    $req.ContentLength = $bytes.Length
    $st = $req.GetRequestStream()
    try { $st.Write($bytes, 0, $bytes.Length) } finally { $st.Dispose() }

    try { $resp = $req.GetResponse(); $code = [int]$resp.StatusCode }
    catch [Net.WebException] {
        if (-not $_.Exception.Response) { throw }
        $resp = $_.Exception.Response; $code = [int]$resp.StatusCode
    }
    $sr = New-Object IO.StreamReader($resp.GetResponseStream())
    try { $out = $sr.ReadToEnd() } finally { $sr.Dispose(); $resp.Dispose() }
    [GC]::Collect()
    return @{ code = $code; body = $out }
}

# --- read and check the payload ----------------------------------------------
if (-not (Test-Path $PayloadFile)) { throw "payload file not found: $PayloadFile" }
$payload = Get-Content $PayloadFile -Raw -Encoding UTF8
$obj = $payload | ConvertFrom-Json      # fail fast on malformed JSON

if (-not $obj.short_description) {
    Write-Warning 'The payload has no short_description. The incident will have no subject line.'
} elseif ($obj.short_description.Length -gt 160) {
    Write-Warning "short_description is $($obj.short_description.Length) characters. ServiceNow truncates at about 160."
}

# --- preview -----------------------------------------------------------------
# The preview needs no session, so a dry run works before the first login.
Write-Host "--- POST /api/now/table/incident  ($PayloadFile)" -ForegroundColor Cyan
foreach ($p in $obj.PSObject.Properties) {
    if ($p.Name -eq 'description') { continue }
    Write-Host ("  {0,-18} : {1}" -f $p.Name, $p.Value)
}
if ($obj.description) {
    Write-Host "  description        :"
    $obj.description -split "`n" | ForEach-Object { Write-Host "    | $_" }
}

if (-not $Submit) { Write-Host "`nDRY RUN - nothing sent." -ForegroundColor Yellow; return }

# --- create ------------------------------------------------------------------
$r = Invoke-SnowPost -Body $payload -Sec $TimeoutSec

# The session idles out after about 30 minutes. Mint a new one and retry once.
# The first attempt failed, so no incident was created and a retry cannot duplicate one.
if ($r.code -eq 401 -and -not $NoAutoRefresh) {
    if (Update-SnowSessionFromChrome) { $r = Invoke-SnowPost -Body $payload -Sec $TimeoutSec }
}

if ($r.code -eq 401) {
    throw 'HTTP 401 - the ServiceNow session expired and could not be renewed from Chrome. Run: C:\<tool-root>\scripts\Get-SnowSessionFromChrome.ps1 -Login'
}
if ($r.code -eq 403) {
    throw 'HTTP 403 - authenticated, but this account cannot create an incident. Not an auth problem.'
}
if ($r.code -ge 400) {
    throw "HTTP $($r.code) : $($r.body.Substring(0, [Math]::Min(300, $r.body.Length)))"
}

$res = ($r.body | ConvertFrom-Json).result
Write-Host "`nCREATED $($res.number)  (HTTP $($r.code))  sys_id=$($res.sys_id)" -ForegroundColor Green

# --- verify ------------------------------------------------------------------
# A 201 means the POST was accepted. Read the record back to confirm what was stored,
# because ServiceNow can silently drop or rewrite a field it does not accept.
if ($NoVerify) { return }
try {
    & (Join-Path $PSScriptRoot 'Invoke-SnowApi.ps1') -Table incident -Query "number=$($res.number)" `
        -Fields 'number,state,category,subcategory,assignment_group,impact,urgency,priority,caller_id,cmdb_ci,short_description' `
        -DisplayValue true -Limit 1
} catch {
    Write-Warning "The incident was created as $($res.number), but the read-back failed: $($_.Exception.Message)"
}
