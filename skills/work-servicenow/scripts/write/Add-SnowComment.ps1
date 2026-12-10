# Add-SnowComment.ps1 - append a comment or a work note to a ServiceNow record.
#
# A WRITE tool. The default is a dry run: it prints the target and the text and sends nothing.
# Pass -Submit to send. Never use -Submit without <user>'s explicit go in the current
# conversation (SERVICENOW.md section 9).
#
# The script writes the `comments` journal field (Additional comments, customer visible).
# Use -WorkNotes to write `work_notes` instead (fulfiller visible).
#
# IMPORTANT: a PATCH on a journal field APPENDS an entry. It never overwrites history. You
# cannot edit or delete a comment after you post it. Get the wording right before you submit.
# To correct an earlier comment, post a new one that says it replaces the earlier comment.
#
# On HTTP 401 the script renews the session with Get-SnowSessionFromChrome.ps1 and retries
# once, the same as Invoke-SnowApi.ps1. Use -NoAutoRefresh to stop that.
# After a successful write it reads the record back and confirms the new entry is present.
#
#   .\Add-SnowComment.ps1 -Table incident -SysId <sys-id> -Text "..."
#   .\Add-SnowComment.ps1 -Table sc_task -SysId <sys_id> -Text "..." -WorkNotes -Submit

[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('sc_req_item','sc_task','sc_request','incident','change_request')][string]$Table,
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-f]{32}$')][string]$SysId,
    [Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$Text,
    [switch]$WorkNotes,
    [switch]$Submit,
    [switch]$NoAutoRefresh,   # do not mint a new session from Chrome on 401
    [switch]$NoVerify,        # skip the read-back check after a successful write
    [int]$TimeoutSec = 120
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$StoreFile = Join-Path $env:LOCALAPPDATA 'SnowAuto\session.dpapi'
$field = if ($WorkNotes) { 'work_notes' } else { 'comments' }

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

function Invoke-SnowPatch {
    param([string]$Body, [int]$Sec)
    # Read the session on every attempt. A refresh replaces the store, so a cached copy is stale.
    $s = Get-SnowSession
    $req = [Net.HttpWebRequest]::Create("$($s.instance)/api/now/table/$Table/$SysId")
    $req.Method  = 'PATCH'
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

# --- preview -----------------------------------------------------------------
# The preview needs no session, so a dry run works before the first login.
Write-Host "--- PATCH $Table/$SysId  field=$field" -ForegroundColor Cyan
$Text -split "`n" | ForEach-Object { Write-Host "  | $_" }
if (-not $Submit) {
    Write-Host "`nDRY RUN - nothing sent. Journal fields are append-only, so review the text now." -ForegroundColor Yellow
    return
}

# --- write -------------------------------------------------------------------
$body = @{ $field = $Text } | ConvertTo-Json -Depth 4
$r = Invoke-SnowPatch -Body $body -Sec $TimeoutSec

# The session idles out after about 30 minutes. Mint a new one and retry once.
if ($r.code -eq 401 -and -not $NoAutoRefresh) {
    if (Update-SnowSessionFromChrome) { $r = Invoke-SnowPatch -Body $body -Sec $TimeoutSec }
}

if ($r.code -eq 401) {
    throw 'HTTP 401 - the ServiceNow session expired and could not be renewed from Chrome. Run: C:\<tool-root>\scripts\Get-SnowSessionFromChrome.ps1 -Login'
}
if ($r.code -eq 403) {
    throw "HTTP 403 - authenticated, but this account cannot write $field on $Table. Not an auth problem."
}
if ($r.code -ge 400) {
    throw "HTTP $($r.code) : $($r.body.Substring(0, [Math]::Min(300, $r.body.Length)))"
}
Write-Host "OK (HTTP $($r.code)) - entry appended to $field" -ForegroundColor Green

# --- verify ------------------------------------------------------------------
# A 200 means the PATCH was accepted. It does not prove the journal entry is present,
# so read the record back and look for the first line of the text.
if ($NoVerify) { return }
$firstLine = ($Text -split "`n" | Where-Object { $_.Trim() } | Select-Object -First 1).Trim()
try {
    $read = & (Join-Path $PSScriptRoot 'Invoke-SnowApi.ps1') -Table $Table `
                -Query "sys_id=$SysId" -Fields "number,$field" -DisplayValue true -Limit 1 -Raw
    if ($read -like "*$firstLine*") {
        Write-Host "VERIFIED - the new entry is present on the record." -ForegroundColor Green
    } else {
        Write-Warning "Could not find the new entry in $field on read-back. Check the record in the UI."
    }
} catch {
    Write-Warning "Read-back check failed: $($_.Exception.Message)"
}
