# Get-SnowAttachment.ps1 - READ-ONLY download of one ServiceNow attachment as raw bytes.
#
# Invoke-SnowApi.ps1 decodes every answer as text and writes it as UTF-8, which breaks binary
# files (xlsx, pdf, png): a BOM is added and bytes above 127 are re-encoded (found 2026-12-02,
# 13,014-byte xlsx written as 21,931 bytes). This helper uses the same DPAPI session store and
# writes the response stream unchanged. GET only. The cookie and token are never printed.
#
#   .\Get-SnowAttachment.ps1 -SysId <sys-id> -OutFile C:\...\template.xlsx
#
# Find the attachment sys_id with:
#   .\Invoke-SnowApi.ps1 -Table sys_attachment -Query "table_sys_id=<record sys_id>" -Fields sys_id,file_name,size_bytes

[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-f]{32}$')][string]$SysId,
    [Parameter(Mandatory)][string]$OutFile,
    [int]$TimeoutSec = 120,
    [switch]$NoAutoRefresh
)
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$StoreFile = Join-Path $env:LOCALAPPDATA 'SnowAuto\session.dpapi'

function Get-SnowSession {
    if (-not (Test-Path $StoreFile)) { throw 'No stored ServiceNow session. Run Get-SnowSessionFromChrome.ps1 -Login' }
    $sec = Get-Content $StoreFile | ConvertTo-SecureString
    $b = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
    try { $json = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($b) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b) }
    return ($json | ConvertFrom-Json)
}

function Invoke-Download {
    $s = Get-SnowSession
    $req = [Net.HttpWebRequest]::Create($s.instance + "/api/now/attachment/$SysId/file")
    $req.Method = 'GET'                         # read-only: never anything else
    $req.Accept = '*/*'
    $req.Timeout = $TimeoutSec * 1000
    $req.ReadWriteTimeout = $TimeoutSec * 1000
    if ($env:HTTPS_PROXY) { $req.Proxy = New-Object Net.WebProxy($env:HTTPS_PROXY, $true) }
    $req.Headers.Add('Cookie', $s.cookie)
    $req.Headers.Add('X-UserToken', $s.token)
    $s = $null
    try { $resp = $req.GetResponse(); $code = [int]$resp.StatusCode }
    catch [Net.WebException] {
        if (-not $_.Exception.Response) { throw }
        $resp = $_.Exception.Response; $code = [int]$resp.StatusCode
    }
    if ($code -ne 200) { $resp.Dispose(); [GC]::Collect(); return $code }
    $dir = Split-Path $OutFile -Parent
    if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $fs = [IO.File]::Create($OutFile)
    try { $resp.GetResponseStream().CopyTo($fs) } finally { $fs.Dispose(); $resp.Dispose() }
    [GC]::Collect()
    return 200
}

$code = Invoke-Download
if ($code -eq 401 -and -not $NoAutoRefresh) {
    Write-Host 'HTTP 401 - minting a fresh ServiceNow session from Chrome...' -ForegroundColor DarkGray
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Get-SnowSessionFromChrome.ps1') | Out-Null
    if ($LASTEXITCODE -eq 0) { $code = Invoke-Download }
}
if ($code -ne 200) { throw "HTTP $code downloading attachment $SysId" }
Write-Host ("HTTP 200, {0} bytes -> {1}" -f (Get-Item $OutFile).Length, $OutFile)
