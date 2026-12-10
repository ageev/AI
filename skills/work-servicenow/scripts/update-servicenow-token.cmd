@echo off
REM update-servicenow-token - refresh the ServiceNow API session from a Copy-as-cURL.
REM Thin shim on PATH; the real script lives under C:\<tool-root> (the endpoint-security
REM agent blocks non-interactive scripts launched from AppData).
REM Usage:  update-servicenow-token            (reads the clipboard)
REM         update-servicenow-token -Path c.txt
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\<tool-root>\scripts\Update-ServicenowCookie.ps1" %*
