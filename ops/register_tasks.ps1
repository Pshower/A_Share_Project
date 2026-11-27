<#
.SYNOPSIS
  Register (or remove) this repository's fixed jobs in the Windows Task Scheduler.

.DESCRIPTION
  Three tasks under the \AShare\ folder, each one fixed command via ops\run_job.ps1:

    AShare-E1Shadow   Mon-Fri 20:00   forward panel + E1 shadow; expires 2026-12-12 (judgment 12-11)
    AShare-Daily      Mon-Fri 21:30   tools.daily_ops --accounts paper
    AShare-Backup     Mon-Fri 22:00   tools.backup (trading days)

  Runs as the current user, only while logged on (so the failure toast can be seen; no stored
  password, no admin rights).  A missed start is NOT run late: the daily chain refuses to book a
  day on another day's prices, so catching up the next morning would only produce a failure.

  The agent-scheduler entries that used to do this (schedule-2a25684d at 20:00, the 21:30 daily
  task, the 22:00 backup, the Saturday fund-flow archive) must be disabled by hand in that
  scheduler, otherwise two writers run the same book.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File ops\register_tasks.ps1            # register / update
  powershell -NoProfile -ExecutionPolicy Bypass -File ops\register_tasks.ps1 -List      # show state
  powershell -NoProfile -ExecutionPolicy Bypass -File ops\register_tasks.ps1 -Unregister
#>
param(
    [switch]$List,
    [switch]$Unregister
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Runner = Join-Path $Root 'ops\run_job.ps1'
$Folder = '\AShare\'
$Weekdays = @('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday')

$Jobs = @(
    @{ Name = 'AShare-E1Shadow'; Job = 'e1';     At = '20:00'; Until = '2026-12-12T23:59:59' },
    @{ Name = 'AShare-Daily';    Job = 'daily';  At = '21:30'; Until = $null },
    @{ Name = 'AShare-Backup';   Job = 'backup'; At = '22:00'; Until = $null }
)

function Show-Tasks {
    Get-ScheduledTask -TaskPath $Folder -ErrorAction SilentlyContinue | ForEach-Object {
        $info = $_ | Get-ScheduledTaskInfo
        [pscustomobject]@{
            Task = $_.TaskName; State = $_.State; LastRun = $info.LastRunTime
            LastResult = $info.LastTaskResult; NextRun = $info.NextRunTime
        }
    } | Format-Table -AutoSize
}

if ($List) { Show-Tasks; return }

if ($Unregister) {
    foreach ($job in $Jobs) {
        Unregister-ScheduledTask -TaskPath $Folder -TaskName $job.Name -Confirm:$false -ErrorAction SilentlyContinue
    }
    Write-Host 'Removed the AShare tasks.'
    return
}

$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) -MultipleInstances IgnoreNew
$settings.StartWhenAvailable = $false

foreach ($job in $Jobs) {
    $arguments = '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{0}" -Job {1}' -f $Runner, $job.Job
    $action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $arguments -WorkingDirectory $Root
    $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $Weekdays -At $job.At
    if ($job.Until) { $trigger.EndBoundary = $job.Until }
    Register-ScheduledTask -TaskPath $Folder -TaskName $job.Name -Action $action -Trigger $trigger `
        -Principal $principal -Settings $settings -Force `
        -Description "A_share_project fixed job '$($job.Job)' via ops\run_job.ps1" | Out-Null
    Write-Host ("registered {0} ({1} Mon-Fri{2})" -f $job.Name, $job.At,
        $(if ($job.Until) { ", until $($job.Until)" } else { '' }))
}
Show-Tasks
