@echo off
REM refresh-snow-session - mint a fresh ServiceNow API session out of Chrome/Entra SSO.
REM Thin shim on PATH; the real script lives under C:\<tool-root> (the endpoint-security
REM agent blocks non-interactive scripts launched from AppData).
REM Usage:  refresh-snow-session -Login     (ONE-TIME: visible window, you do the SSO)
REM         refresh-snow-session            (unattended refresh, no window)
REM         refresh-snow-session -SelfTest  (Chrome/CDP plumbing check, no ServiceNow)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\<tool-root>\scripts\Get-SnowSessionFromChrome.ps1" %*
