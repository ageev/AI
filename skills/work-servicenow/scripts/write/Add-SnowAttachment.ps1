# Add-SnowAttachment.ps1 - attach a local file to an existing ServiceNow record (incident, RITM, ...).
#
# A WRITE tool. The default is a dry run: it prints what it would attach and sends nothing.
# Pass -Submit to upload. Never use -Submit without <user>'s explicit go in the current conversation
# (SERVICENOW.md section 9). Session handling is the same as New-SnowCatalogRequest.ps1.
#
#   .\Add-SnowAttachment.ps1 -Table incident -Number <INC> -Path C:\x\file.html           # preview
#   .\Add-SnowAttachment.ps1 -Table incident -Number <INC> -Path C:\x\file.html -Submit   # upload
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Table,
    [Parameter(Mandatory)][string]$Number,
    [Parameter(Mandatory)][string]$Path,
    [string]$ContentType,
    [switch]$Submit,
    [int]$TimeoutSec = 300
)
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$StoreFile = Join-Path $env:LOCALAPPDATA 'SnowAuto\session.dpapi'
if (-not (Test-Path $StoreFile)) { throw 'No stored ServiceNow session. Run: update-servicenow-token' }
$sec = Get-Content $StoreFile | ConvertTo-SecureString
$b = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
try { $s = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($b) | ConvertFrom-Json } finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b) }

function Invoke-Snow([string]$Method, [string]$Rel, [string]$Ct = 'application/json', [byte[]]$Raw) {
    $req = [Net.HttpWebRequest]::Create($s.instance + $Rel)
    $req.Method = $Method; $req.Accept = 'application/json'
    $req.Timeout = $TimeoutSec * 1000; $req.ReadWriteTimeout = $TimeoutSec * 1000
    if ($env:HTTPS_PROXY) { $req.Proxy = New-Object Net.WebProxy($env:HTTPS_PROXY, $true) }
    $req.Headers.Add('Cookie', $s.cookie); $req.Headers.Add('X-UserToken', $s.token)
    if ($Raw) { $req.ContentType = $Ct; $req.ContentLength = $Raw.Length; $st = $req.GetRequestStream(); try { $st.Write($Raw, 0, $Raw.Length) } finally { $st.Dispose() } }
    try { $resp = $req.GetResponse(); $code = [int]$resp.StatusCode }
    catch [Net.WebException] { if (-not $_.Exception.Response) { throw }; $resp = $_.Exception.Response; $code = [int]$resp.StatusCode }
    $sr = New-Object IO.StreamReader($resp.GetResponseStream()); try { $text = $sr.ReadToEnd() } finally { $sr.Dispose(); $resp.Dispose() }
    if ($code -eq 401) { throw 'HTTP 401 - session expired. Run: update-servicenow-token' }
    if ($code -ge 400) { throw "HTTP $code on $Method $Rel : $($text.Substring(0,[Math]::Min(400,$text.Length)))" }
    return $text
}

if (-not (Test-Path $Path)) { throw "file not found: $Path" }
$name = Split-Path $Path -Leaf
$ct = if ($ContentType) { $ContentType } else {
    switch -Wildcard ($name) { '*.html' { 'text/html' } '*.txt' { 'text/plain' } '*.pdf' { 'application/pdf' } '*.xlsx' { 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' } '*.xls' { 'application/vnd.ms-excel' } default { 'application/octet-stream' } } }
$rec = (Invoke-Snow GET "/api/now/table/$Table`?sysparm_query=number=$Number&sysparm_fields=sys_id,number&sysparm_limit=1" | ConvertFrom-Json).result
if (-not $rec) { throw "record not found: $Table $Number" }
Write-Host "--- $Table $Number ($($rec[0].sys_id)) <- $name ($((Get-Item $Path).Length) bytes, $ct)" -ForegroundColor Cyan
if (-not $Submit) { Write-Host 'DRY RUN - nothing sent. Re-run with -Submit to upload.' -ForegroundColor Yellow; return }
$q = "table_name=$Table&table_sys_id=$($rec[0].sys_id)&file_name=$([Uri]::EscapeDataString($name))"
Invoke-Snow POST "/api/now/attachment/file?$q" $ct ([IO.File]::ReadAllBytes($Path)) | Out-Null
Write-Host "  attached $name" -ForegroundColor Green
