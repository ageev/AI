# Get-SnowSessionFromChrome.ps1 - mint a fresh ServiceNow API session from Chrome/SSO.
#
# Replaces the manual "DevTools -> Copy as cURL -> Update-ServicenowCookie.ps1" loop
# (SERVICENOW.md section 5). It drives a DEDICATED Chrome profile over the DevTools
# protocol (CDP), lets Entra SSO establish the session, captures the exact same pair
# the manual flow captures - full Cookie header (incl. HttpOnly + LB affinity cookies)
# and the X-UserToken (g_ck) CSRF token - from a real /api/now/ XHR, verifies it live,
# and stores it DPAPI-encrypted in the SAME store Invoke-SnowApi.ps1 already reads.
#
#   .\Get-SnowSessionFromChrome.ps1 -SelfTest   # plumbing check, no SNOW, no secrets
#   .\Get-SnowSessionFromChrome.ps1 -Login      # ONE-TIME: visible window, you do SSO
#   .\Get-SnowSessionFromChrome.ps1             # unattended refresh (headless)
#
# Why a dedicated profile and not your everyday one:
#   * Chrome 136+ refuses --remote-debugging-port on the DEFAULT user-data-dir.
#   * Your real profile is never opened, never read, never risked; this profile holds
#     nothing but the ServiceNow/Entra session.
#   * Decrypting Chrome's on-disk cookie DB is deliberately NOT done - that is the
#     infostealer technique endpoint-security agents flag, and Chrome's app-bound encryption
#     (127+) blocks it anyway.
#
# Secret discipline: values move Chrome -> DPAPI store inside this process only.
# Nothing is printed, logged, or passed as an argument - output is names/lengths only.

[CmdletBinding()]
param(
    [string]$Instance = 'https://<instance>.service-now.com',
    [string]$ProfileDir = (Join-Path $env:LOCALAPPDATA 'SnowAuto\chrome-profile'),
    [switch]$Login,              # interactive: visible window, waits for you to finish SSO
    [switch]$Visible,            # show the window without waiting for a login
    [switch]$KeepOpen,           # leave the automation Chrome running afterwards
    [switch]$SelfTest,           # verify Chrome+CDP plumbing only; never touches SNOW
    [int]$TimeoutSec = 90,       # unattended capture budget
    [int]$LoginTimeoutSec = 300  # how long -Login waits for you at the SSO screen
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$StoreDir  = Join-Path $env:LOCALAPPDATA 'SnowAuto'
$StoreFile = Join-Path $StoreDir 'session.dpapi'
$PortFile  = Join-Path $ProfileDir 'DevToolsActivePort'
if ($Login) { $Visible = $true }

# --- Chrome ------------------------------------------------------------------

function Resolve-Chrome {
    $c = @(
        (Join-Path $env:ProgramFiles 'Google\Chrome\Application\chrome.exe'),
        (Join-Path ${env:ProgramFiles(x86)} 'Google\Chrome\Application\chrome.exe'),
        (Join-Path $env:LOCALAPPDATA 'Google\Chrome\Application\chrome.exe')
    )
    foreach ($p in $c) { if ($p -and (Test-Path $p)) { return $p } }
    throw 'chrome.exe not found in the standard install locations'
}

function Test-CdpPort {
    param([int]$Port)
    try {
        $v = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/json/version" -TimeoutSec 5
        return $v
    } catch { return $null }
}

function Get-LivePort {
    if (-not (Test-Path $PortFile)) { return 0 }
    try { $p = [int]((Get-Content $PortFile -TotalCount 1).Trim()) } catch { return 0 }
    if ($p -gt 0 -and (Test-CdpPort -Port $p)) { return $p }
    return 0
}

function Start-SnowChrome {
    param([switch]$Headless)

    $port = Get-LivePort
    if ($port -gt 0) {
        Write-Host "reusing the automation Chrome already running on CDP port $port" -ForegroundColor DarkGray
        return @{ Port = $port; Process = $null; Reused = $true }
    }

    if (-not (Test-Path $ProfileDir)) { New-Item -ItemType Directory -Path $ProfileDir -Force | Out-Null }
    Remove-Item $PortFile -ErrorAction SilentlyContinue   # stale file from a previous run

    $chrome = Resolve-Chrome
    $chromeArgs = @(
        "--user-data-dir=$ProfileDir"      # MUST be non-default or 136+ ignores the debug port
        '--remote-debugging-port=0'        # 0 = pick a free port, written to DevToolsActivePort
        '--no-first-run'
        '--no-default-browser-check'
        '--disable-session-crashed-bubble'
        '--hide-crash-restore-bubble'
        '--disable-popup-blocking'
        '--window-size=1280,900'
        'about:blank'
    )
    if ($Headless) { $chromeArgs = @('--headless=new') + $chromeArgs }

    $proc = Start-Process -FilePath $chrome -ArgumentList $chromeArgs -PassThru
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Milliseconds 500
        $port = Get-LivePort
        if ($port -gt 0) { break }
        if ($proc.HasExited) { throw "Chrome exited immediately (code $($proc.ExitCode)) - check enterprise policy RemoteDebuggingAllowed" }
    }
    if ($port -le 0) { throw 'Chrome did not expose a DevTools port within 30 s' }
    Write-Host ("started automation Chrome (pid $($proc.Id), CDP port $port" + $(if ($Headless) { ', headless' } else { ', visible' }) + ')') -ForegroundColor DarkGray
    return @{ Port = $port; Process = $proc; Reused = $false }
}

# --- minimal CDP client (WebSocket, no external deps) ------------------------

function Connect-Cdp {
    param([string]$WsUrl)
    $ws = New-Object System.Net.WebSockets.ClientWebSocket
    $ws.Options.KeepAliveInterval = [TimeSpan]::FromSeconds(30)
    if (-not $ws.ConnectAsync([Uri]$WsUrl, [Threading.CancellationToken]::None).Wait(15000)) {
        throw 'timed out opening the CDP websocket'
    }
    if ($ws.State -ne [Net.WebSockets.WebSocketState]::Open) { throw "CDP websocket state $($ws.State)" }
    return @{ ws = $ws; id = 0 }
}

function Send-Cdp {
    param($C, [string]$Method, $Params)
    $C.id++
    $msg = @{ id = $C.id; method = $Method }
    if ($Params) { $msg['params'] = $Params }
    $json = $msg | ConvertTo-Json -Depth 10 -Compress
    $b = [Text.Encoding]::UTF8.GetBytes($json)
    $seg = [ArraySegment[byte]]::new($b, 0, $b.Length)
    if (-not $C.ws.SendAsync($seg, [Net.WebSockets.WebSocketMessageType]::Text, $true,
            [Threading.CancellationToken]::None).Wait(10000)) {
        throw "timed out sending $Method"
    }
    return $C.id
}

function Read-Cdp {
    param($C, [int]$TimeoutMs = 30000)
    $buf = New-Object byte[] 65536
    $sb  = New-Object System.Text.StringBuilder
    while ($true) {
        $seg  = [ArraySegment[byte]]::new($buf, 0, $buf.Length)
        $task = $C.ws.ReceiveAsync($seg, [Threading.CancellationToken]::None)
        try { $ok = $task.Wait($TimeoutMs) }
        catch {
            # a faulted receive means the target went away (renderer swap on a
            # cross-origin navigation, tab closed) - surface it as reconnectable
            $ex = $_.Exception; while ($ex.InnerException) { $ex = $ex.InnerException }
            throw "CDP_DROPPED: $($ex.Message)"
        }
        if (-not $ok) { throw 'CDP_TIMEOUT' }
        $res = $task.Result
        if ($res.MessageType -eq [Net.WebSockets.WebSocketMessageType]::Close) { throw 'CDP_CLOSED' }
        [void]$sb.Append([Text.Encoding]::UTF8.GetString($buf, 0, $res.Count))
        if ($res.EndOfMessage) { break }
    }
    return ($sb.ToString() | ConvertFrom-Json)
}

function Invoke-Cdp {
    param($C, [string]$Method, $Params, [int]$TimeoutMs = 30000)
    $id = Send-Cdp -C $C -Method $Method -Params $Params
    while ($true) {
        $m = Read-Cdp -C $C -TimeoutMs $TimeoutMs
        if ($m.PSObject.Properties.Name -contains 'id' -and $m.id -eq $id) {
            if ($m.PSObject.Properties.Name -contains 'error') { throw "$Method -> $($m.error.message)" }
            return $m.result
        }
    }
}

function Get-HeaderValue {
    # CDP hands headers back with their on-the-wire casing; look them up case-insensitively.
    param($Headers, [string]$Name)
    if (-not $Headers) { return $null }
    foreach ($p in $Headers.PSObject.Properties) {
        if ($p.Name -ieq $Name) { return $p.Value }
    }
    return $null
}

function Get-PageTarget {
    param([int]$Port)
    $list = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/json/list" -TimeoutSec 10
    $pages = @($list | Where-Object { $_.type -eq 'page' })
    $onSnow = @($pages | Where-Object { $_.url -like "$Instance*" })
    if ($onSnow.Count -gt 0) { return $onSnow[0] }
    if ($pages.Count -gt 0)  { return $pages[0] }
    # Chrome 111+ requires PUT on /json/new
    return Invoke-RestMethod -Uri "http://127.0.0.1:$Port/json/new?about:blank" -Method Put -TimeoutSec 10
}

function Close-SnowChrome {
    param($Chrome, [switch]$Force)
    if (-not $Chrome) { return }
    if ($KeepOpen -and -not $Force) { return }
    try {
        $v = Test-CdpPort -Port $Chrome.Port
        if ($v -and $v.webSocketDebuggerUrl) {
            $b = Connect-Cdp -WsUrl $v.webSocketDebuggerUrl
            [void](Send-Cdp -C $b -Method 'Browser.close')
            Start-Sleep -Milliseconds 800
        }
    } catch {}
    if ($Chrome.Process -and -not $Chrome.Process.HasExited) {
        try { Stop-Process -Id $Chrome.Process.Id -Force -ErrorAction SilentlyContinue } catch {}
    }
}

# --- live verification (same recipe as Update-ServicenowCookie.ps1) ----------

function Test-SnowSession {
    param([string]$Cookie, [string]$Token)
    $req = [Net.HttpWebRequest]::Create("$Instance/api/now/ui/user/current_user")
    $req.Method = 'GET'
    $req.Timeout = 60000
    $req.Accept = 'application/json'
    if ($env:HTTPS_PROXY) { $req.Proxy = New-Object Net.WebProxy($env:HTTPS_PROXY, $true) }
    $req.Headers.Add('Cookie', $Cookie)
    $req.Headers.Add('X-UserToken', $Token)
    try { $resp = $req.GetResponse(); $code = [int]$resp.StatusCode }
    catch [Net.WebException] {
        if (-not $_.Exception.Response) { throw }
        $resp = $_.Exception.Response; $code = [int]$resp.StatusCode
    }
    $sr = New-Object IO.StreamReader($resp.GetResponseStream())
    try { $body = $sr.ReadToEnd() } finally { $sr.Dispose(); $resp.Dispose() }
    $who = ''
    if ($code -eq 200) {
        try { $j = $body | ConvertFrom-Json; $who = $j.result.user_name; if (-not $who) { $who = $j.result.name } } catch {}
    }
    return @{ code = $code; who = $who }
}

# --- capture ----------------------------------------------------------------

function Connect-PageAndEnable {
    param([int]$Port)
    $t = Get-PageTarget -Port $Port
    $c = Connect-Cdp -WsUrl $t.webSocketDebuggerUrl
    [void](Invoke-Cdp -C $c -Method 'Page.enable')
    [void](Invoke-Cdp -C $c -Method 'Runtime.enable')
    [void](Invoke-Cdp -C $c -Method 'Network.enable' -Params @{
        maxTotalBufferSize = 262144; maxResourceBufferSize = 262144 })
    return $c
}

function Get-SnowPairFromChrome {
    param([int]$Port, [int]$BudgetSec, [switch]$WaitForHuman)

    $C = Connect-PageAndEnable -Port $Port

    $tokens  = @{}   # requestId -> X-UserToken  (from requestWillBeSent)
    $cookies = @{}   # requestId -> Cookie header (from requestWillBeSentExtraInfo)
    $lastUrl = ''
    $sawSso  = $false

    [void](Send-Cdp -C $C -Method 'Page.navigate' -Params @{ url = "$Instance/now/nav/ui" })

    $sw = [Diagnostics.Stopwatch]::StartNew()
    $reloaded = $false
    while ($sw.Elapsed.TotalSeconds -lt $BudgetSec) {
        try { $m = Read-Cdp -C $C -TimeoutMs 15000 } catch {
            $msg = $_.Exception.Message
            if ($msg -like 'CDP_DROPPED*') {
                # renderer swapped (SSO redirect crosses origins) - re-attach and keep listening
                Write-Verbose "re-attaching after: $msg"
                Start-Sleep -Milliseconds 500
                $C = Connect-PageAndEnable -Port $Port
                continue
            }
            if ($msg -eq 'CDP_TIMEOUT') {
                # quiet line. While a human is typing at the SSO screen, NEVER reload
                # (it would wipe the form) - just keep the socket busy and wait.
                if ($WaitForHuman)  { [void](Send-Cdp -C $C -Method 'Runtime.evaluate' -Params @{ expression = '1' }); continue }
                if (-not $reloaded) { [void](Send-Cdp -C $C -Method 'Page.reload'); $reloaded = $true; continue }
                break
            }
            throw
        }

        $method = $null
        if ($m.PSObject.Properties.Name -contains 'method') { $method = $m.method }

        switch ($method) {
            'Network.requestWillBeSent' {
                $u = $m.params.request.url
                if ($u -like "$Instance/api/*" -or $u -like "$Instance/*api/now/*") {
                    $t = Get-HeaderValue -Headers $m.params.request.headers -Name 'X-UserToken'
                    if ($t) { $tokens[$m.params.requestId] = $t }
                }
                if ($u -match 'login\.microsoftonline\.com|adfs|/oauth_redirect|saml') { $sawSso = $true }
            }
            'Network.requestWillBeSentExtraInfo' {
                $ck = Get-HeaderValue -Headers $m.params.headers -Name 'Cookie'
                if ($ck) { $cookies[$m.params.requestId] = $ck }
            }
            'Page.frameNavigated' {
                if ($m.params.frame.parentId -eq $null) { $lastUrl = $m.params.frame.url }
            }
        }

        foreach ($rid in @($tokens.Keys)) {
            if ($cookies.ContainsKey($rid)) {
                $sw.Stop()
                return @{ cookie = $cookies[$rid]; token = $tokens[$rid]; source = 'xhr'; sso = $sawSso; url = $lastUrl }
            }
        }
    }

    # Fallback: assemble the Cookie header from the cookie jar + read g_ck off the page.
    try {
        $g = Invoke-Cdp -C $C -Method 'Runtime.evaluate' -Params @{
            expression = 'String(window.g_ck || (window.NOW && window.NOW.g_ck) || "")'
            returnByValue = $true }
        $tok = $g.result.value
        $jar = Invoke-Cdp -C $C -Method 'Network.getCookies' -Params @{ urls = @($Instance) }
        if ($tok -and $jar.cookies.Count -gt 0) {
            $hdr = (($jar.cookies | ForEach-Object { "$($_.name)=$($_.value)" }) -join '; ')
            return @{ cookie = $hdr; token = $tok; source = 'jar+g_ck'; sso = $sawSso; url = $lastUrl }
        }
    } catch {}

    return @{ cookie = $null; token = $null; source = 'none'; sso = $sawSso; url = $lastUrl }
}

# --- main -------------------------------------------------------------------

if ($SelfTest) {
    $chrome = Start-SnowChrome -Headless:(-not $Visible)
    try {
        $t = Get-PageTarget -Port $chrome.Port
        $c = Connect-Cdp -WsUrl $t.webSocketDebuggerUrl
        $r = Invoke-Cdp -C $c -Method 'Runtime.evaluate' -Params @{ expression = '2+2'; returnByValue = $true }
        $v = Test-CdpPort -Port $chrome.Port
        Write-Host "OK  CDP plumbing works - $($v.Browser), Runtime.evaluate 2+2 = $($r.result.value)" -ForegroundColor Green
        Write-Host "    profile: $ProfileDir" -ForegroundColor DarkGray
    } finally { Close-SnowChrome -Chrome $chrome }
    exit 0
}

$chrome = Start-SnowChrome -Headless:(-not $Visible)
try {
    if ($Login) {
        Write-Host ''
        Write-Host 'A Chrome window is opening on the automation profile.' -ForegroundColor Cyan
        Write-Host 'Sign in to ServiceNow there with SSO (and tick "stay signed in" if offered).' -ForegroundColor Cyan
        Write-Host 'Type your password ONLY in that window - never in this chat. Then leave it alone.' -ForegroundColor Cyan
        Write-Host ''
    }

    $budget = $TimeoutSec
    if ($Login) { $budget = $LoginTimeoutSec }
    $pair = Get-SnowPairFromChrome -Port $chrome.Port -BudgetSec $budget -WaitForHuman:$Login

    # Escalation ladder: some Conditional Access checks only pass in a real (non-headless)
    # window. If headless came back empty, retry once with a visible window before giving up.
    if ((-not $pair.cookie) -and (-not $Visible)) {
        Write-Host 'headless capture came up empty - retrying once in a visible window...' -ForegroundColor DarkGray
        Close-SnowChrome -Chrome $chrome -Force   # same profile = Chrome singleton; must exit first
        Start-Sleep -Seconds 2
        $chrome = Start-SnowChrome
        $pair = Get-SnowPairFromChrome -Port $chrome.Port -BudgetSec $TimeoutSec
    }

    if (-not $pair.cookie -or -not $pair.token) {
        Write-Host 'FAILED to capture a session from Chrome.' -ForegroundColor Red
        if ($pair.sso -or ($pair.url -and $pair.url -notlike "$Instance*")) {
            Write-Host "the profile is not signed in (last top-level URL: $($pair.url))" -ForegroundColor Yellow
            Write-Host 'fix: run once interactively ->  .\Get-SnowSessionFromChrome.ps1 -Login' -ForegroundColor Yellow
            exit 2
        }
        Write-Host 'no /api/now/ XHR carrying X-UserToken was seen in the budget - retry, or use -Login -Visible to watch.' -ForegroundColor Yellow
        exit 2
    }

    $v = Test-SnowSession -Cookie $pair.cookie -Token $pair.token
    if ($v.code -ne 200) {
        Write-Host "captured a pair but verification returned HTTP $($v.code) - NOT stored." -ForegroundColor Red
        if ($v.code -eq 401) { Write-Host 'the session died between capture and verify, or the proxy stripped it - just re-run.' -ForegroundColor Yellow }
        exit 1
    }

    if (-not (Test-Path $StoreDir)) { New-Item -ItemType Directory -Path $StoreDir -Force | Out-Null }
    $payload = (@{ cookie = $pair.cookie; token = $pair.token; instance = $Instance } | ConvertTo-Json -Compress)
    ConvertTo-SecureString $payload -AsPlainText -Force | ConvertFrom-SecureString | Set-Content $StoreFile -Encoding ascii

    Write-Host "OK  session verified live as '$($v.who)' (HTTP 200), stored DPAPI-encrypted -> $StoreFile" -ForegroundColor Green
    Write-Host "    captured via $($pair.source); cookie length $($pair.cookie.Length), token length $($pair.token.Length)" -ForegroundColor DarkGray
    Write-Host '    ServiceNow idles out in ~30 min - just re-run this (no window, no clipboard, no cURL).' -ForegroundColor DarkGray
    exit 0
}
finally {
    $pair = $null; $payload = $null
    [GC]::Collect()
    Close-SnowChrome -Chrome $chrome
}
