# E11 watchdog. Runs on a Scheduled Task every 5 minutes, no elevation.
#
# Why this exists. The run_e11_all.sh -> e11_pd_operating_4d.py process tree has been
# killed repeatedly and unpredictably on this host, sometimes leaving the bash
# orchestrator alive to retry on its own (rc=143 or rc=130 on the python leaf), and
# sometimes taking the WHOLE tree down at once (bash included), which no in-process
# retry loop can recover from. Training itself is resumable (see certified_train.py,
# checkpoint_every in configs/pd_operating_4d.yaml), so the only thing actually needed
# after a full-tree kill is: notice, and relaunch. This automates exactly the manual
# WMI relaunch that was being done by hand.
#
# Register with (no admin needed, current user, runs whether interactive or not once
# registered -- but still subject to whatever has been killing everything else in this
# session; this reduces manual relaunching, it does not claim to fix the root cause):
#   schtasks /create /tn E11_watchdog /sc minute /mo 5 /f `
#     /tr "powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\Users\sehaj\cnl-work\experiments\e11_watchdog.ps1"
# Unregister with:
#   schtasks /delete /tn E11_watchdog /f

$root = "C:\Users\sehaj\cnl-work"
$log = "$root\e11_watchdog.log"
$lockFile = "$root\.e11_run.lock"

function Log($msg) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" | Out-File -FilePath $log -Append -Encoding utf8
}

$seeds = 0..4
$done = $true
foreach ($k in $seeds) {
    if (-not (Test-Path "$root\results\e11_seed$k.json")) { $done = $false }
}
if ($done) {
    Log "all 5 seeds complete, nothing to do (leaving task registered; delete manually)"
    exit 0
}

$alive = $false
if (Test-Path $lockFile) {
    $lockPid = Get-Content $lockFile -ErrorAction SilentlyContinue
    if ($lockPid -and (Get-Process -Id $lockPid -ErrorAction SilentlyContinue)) {
        $alive = $true
    }
}

if ($alive) {
    Log "orchestrator pid $lockPid alive, nothing to do"
    exit 0
}

Log "orchestrator not running, relaunching"
$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = "cmd.exe /c $root\experiments\run_e11_all.cmd"
}
Log "relaunch ReturnValue=$($result.ReturnValue) ProcessId=$($result.ProcessId)"
