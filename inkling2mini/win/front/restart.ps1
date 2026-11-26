# Redeploy and restart the inkfront task: stop it and its processes, run install.cmd, start it again.
#   powershell -ExecutionPolicy Bypass -File front\restart.ps1      (from the repo, after build.cmd)
$ErrorActionPreference = 'Stop'
schtasks /end /tn inkfront | Out-Null
Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -eq 'python.exe' -and $_.CommandLine -match 'inkfront\.py') -or
    ($_.Name -eq 'inkling.exe' -and $_.ExecutablePath -like "$env:USERPROFILE\inkfront\*") -or
    ($_.Name -in 'cmd.exe', 'conhost.exe' -and $_.CommandLine -match 'inkfront\\run\.cmd')
} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
# Windows locks a running exe: wait until the engine is gone before install.cmd copies over it
for ($i = 0; $i -lt 30 -and (Get-Process inkling -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -like "$env:USERPROFILE\inkfront\*" }); $i++) { Start-Sleep -Seconds 1 }
& "$PSScriptRoot\install.cmd"
if ($LASTEXITCODE -ne 0) { throw 'install.cmd failed' }
schtasks /run /tn inkfront | Out-Null
Write-Output 'inkfront restarted'
