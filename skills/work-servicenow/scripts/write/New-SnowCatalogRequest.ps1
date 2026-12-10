# New-SnowCatalogRequest.ps1 - order ONE ServiceNow catalog request, with an attachment.
#
# The general catalog-ordering writer. It is deliberately
# separate from Invoke-SnowApi.ps1 (GET-only) per SERVICENOW.md section 9, and it
# defaults to -DryRun: it prints the exact payload and sends nothing unless -Submit
# is passed. Never call it with -Submit without <user>'s explicit go in the current
# conversation (SERVICENOW.md section 9).
#
# Flow on this instance (SERVICENOW.md section 9):
#   POST .../items/{item}/order_now   -> returns {cart_id} only (it STAGES the cart)
#   POST .../cart/submit_order        -> returns request_number / request_id
#   GET  sc_req_item?request=<id>     -> the RITM (may lag a second or two)
#   POST /api/now/attachment/file     -> attach the .xls to the RITM
#
#   .\New-SnowCatalogRequest.ps1 -ItemSysId <sys_id> -Variables @{...} -AttachmentPath x.xls
#   .\New-SnowCatalogRequest.ps1 ... -Submit          # actually order it

[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ItemSysId,
    [Parameter(Mandatory)][hashtable]$Variables,
    [string]$AttachmentPath,
    [string]$AttachmentContentType,
    [switch]$Submit,
    [int]$TimeoutSec = 120
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$StoreFile = Join-Path $env:LOCALAPPDATA 'SnowAuto\session.dpapi'

function Get-SnowSession {
    if (-not (Test-Path $StoreFile)) {
        throw "No stored ServiceNow session. Run: update-servicenow-token"
    }
    $sec = Get-Content $StoreFile | ConvertTo-SecureString
    $b = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
    try { $json = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($b) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b) }
    return ($json | ConvertFrom-Json)
}

$s = Get-SnowSession

function Invoke-Snow {
    param(
        [string]$Method, [string]$Path, [string]$Body,
        [string]$ContentType = 'application/json',
        [byte[]]$Raw
    )
    $req = [Net.HttpWebRequest]::Create($s.instance + $Path)
    $req.Method  = $Method
    $req.Accept  = 'application/json'
    $req.Timeout = $TimeoutSec * 1000
    $req.ReadWriteTimeout = $TimeoutSec * 1000
    if ($env:HTTPS_PROXY) { $req.Proxy = New-Object Net.WebProxy($env:HTTPS_PROXY, $true) }
    $req.Headers.Add('Cookie', $s.cookie)
    $req.Headers.Add('X-UserToken', $s.token)      # mandatory on POST, not just GET
    if ($Method -ne 'GET') {
        $req.ContentType = $ContentType
        $bytes = if ($Raw) { $Raw } else { [Text.Encoding]::UTF8.GetBytes($Body) }
        $req.ContentLength = $bytes.Length
        $st = $req.GetRequestStream()
        try { $st.Write($bytes, 0, $bytes.Length) } finally { $st.Dispose() }
    }
    try { $resp = $req.GetResponse(); $code = [int]$resp.StatusCode }
    catch [Net.WebException] {
        if (-not $_.Exception.Response) { throw }
        $resp = $_.Exception.Response; $code = [int]$resp.StatusCode
    }
    $sr = New-Object IO.StreamReader($resp.GetResponseStream())
    try { $text = $sr.ReadToEnd() } finally { $sr.Dispose(); $resp.Dispose() }
    if ($code -eq 401) { throw 'HTTP 401 - session expired. Run: update-servicenow-token' }
    if ($code -ge 400) { throw "HTTP $code on $Method $Path : $($text.Substring(0,[Math]::Min(400,$text.Length)))" }
    return $text
}

# --- preview ----------------------------------------------------------------
$payload = @{ sysparm_quantity = '1'; variables = $Variables } | ConvertTo-Json -Depth 8
Write-Host "--- catalog item: $ItemSysId" -ForegroundColor Cyan
Write-Host $payload
if ($AttachmentPath) {
    if (-not (Test-Path $AttachmentPath)) { throw "attachment not found: $AttachmentPath" }
    Write-Host "--- attachment: $AttachmentPath ($((Get-Item $AttachmentPath).Length) bytes)" -ForegroundColor Cyan
}

if (-not $Submit) {
    Write-Host "DRY RUN - nothing sent. Re-run with -Submit to order." -ForegroundColor Yellow
    return
}

# --- order ------------------------------------------------------------------
$r1 = Invoke-Snow -Method POST -Path "/api/sn_sc/servicecatalog/items/$ItemSysId/order_now" -Body $payload
$cartId = ($r1 | ConvertFrom-Json).result.cart_id
Write-Host "staged cart: $cartId" -ForegroundColor DarkGray

$r2 = Invoke-Snow -Method POST -Path '/api/sn_sc/servicecatalog/cart/submit_order' -Body '{}'
$res = ($r2 | ConvertFrom-Json).result
$reqNum = $res.request_number
$reqId  = $res.request_id
if (-not $reqNum) { throw "submit_order returned no request_number: $($r2.Substring(0,[Math]::Min(300,$r2.Length)))" }
Write-Host "created $reqNum" -ForegroundColor Green

# The RITM can lag a moment behind the REQ.
$ritmNum = $null; $ritmSys = $null
for ($i = 0; $i -lt 10; $i++) {
    Start-Sleep -Seconds 2
    $t = Invoke-Snow -Method GET -Path ("/api/now/table/sc_req_item?sysparm_query=request=$reqId&sysparm_fields=number,sys_id&sysparm_limit=5")
    $rows = @(($t | ConvertFrom-Json).result)
    if ($rows.Count -gt 0 -and $rows[0].number) { $ritmNum = $rows[0].number; $ritmSys = $rows[0].sys_id; break }
}
if (-not $ritmNum) { Write-Host "WARNING: $reqNum created but its RITM has not appeared yet - attach manually." -ForegroundColor Yellow; return }
Write-Host "  -> $ritmNum" -ForegroundColor Green

# --- attach -----------------------------------------------------------------
# Attachment-type VARIABLES cannot be filled after submit (403 / silently ignored);
# a normal attachment on the RITM is what fulfillers actually read.
if ($AttachmentPath) {
    $name = Split-Path $AttachmentPath -Leaf
    $bytes = [IO.File]::ReadAllBytes($AttachmentPath)
    $q = "table_name=sc_req_item&table_sys_id=$ritmSys&file_name=$([Uri]::EscapeDataString($name))"
    # Content type must match the real file: .xls -> application/vnd.ms-excel,
    # .xlsx -> application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.
    $ct = if ($AttachmentContentType) { $AttachmentContentType }
          elseif ($name -like '*.xlsx') { 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' }
          elseif ($name -like '*.docx') { 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' }
          else { 'application/vnd.ms-excel' }
    Invoke-Snow -Method POST -Path "/api/now/attachment/file?$q" -ContentType $ct -Raw $bytes | Out-Null
    Write-Host "  attached $name" -ForegroundColor Green
}

[pscustomobject]@{ REQ = $reqNum; RITM = $ritmNum; RITM_sys_id = $ritmSys }
