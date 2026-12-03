<#
.SYNOPSIS
  Run one scheduled job of this repository and leave a record a human will see.

.DESCRIPTION
  The jobs used to be started by an agent scheduler that prompted a model to run the commands.
  It stopped silently after 2026-11-20 and nobody noticed for a week.  This wrapper is what the
  Windows Task Scheduler calls instead: no model in the write path, one fixed command per job,
  a log file per run, and a toast plus a line in logs/jobs/FAILED.txt when anything goes wrong.

  Jobs (the whole list -- adding one is a code change, reviewed like any other):
    daily   tools.daily_ops --accounts paper     (21:30; live is not advised: no real account)
    backup  tools.backup                          (22:00, trading days only)
    e1      tools.forward_panel, tools.shadow_run (20:00, trading days only, until the first
                                                    E1 judgment on 2026-12-11)

  Exit codes: 0 ok or market closed; anything else is a failure and is surfaced.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File ops\run_job.ps1 -Job daily
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('daily', 'backup', 'e1')]
    [string]$Job,
    [string]$Python = $(if ($env:ASHARE_PY) { $env:ASHARE_PY } else { 'D:\ProgramFiles\Anaconda3\envs\AShareGPU\python.exe' }),
    [switch]$NoToast
)

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = 'utf-8'
# PowerShell decodes a native command's output with the console code page (cp936 here); python is
# told to write UTF-8 above, so the reader has to agree or every Chinese line in the log is garbage.
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$Today = Get-Date -Format 'yyyy-MM-dd'
$LogDir = Join-Path $Root "logs\jobs\$Job"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir "$Today.log"
$History = Join-Path $Root 'logs\jobs\history.tsv'
$Failed = Join-Path $Root 'logs\jobs\FAILED.txt'

function Write-Log([string]$text) {
    "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $text | Out-File -FilePath $Log -Append -Encoding utf8
}

function Invoke-Py([string[]]$arguments) {
    Write-Log ("> python " + ($arguments -join ' '))
    & $Python @arguments 2>&1 | ForEach-Object { "$_" } | Out-File -FilePath $Log -Append -Encoding utf8
    $code = $LASTEXITCODE
    Write-Log "exit $code"
    return $code
}

function Test-TradingDay {
    # 0 = trading day, 3 = closed; anything else means the calendar itself could not answer,
    # which is a failure (the calendar raises past its end on purpose -- see trading_calendar.py).
    $probe = "import sys; from tools import trading_calendar as t; sys.exit(0 if t.is_trading_day('$Today') else 3)"
    return (Invoke-Py @('-B', '-c', $probe))
}

function Show-Failure([string]$title, [string]$body) {
    "{0}`t{1}`t{2}" -f (Get-Date -Format 's'), $Job, $body | Out-File -FilePath $Failed -Append -Encoding utf8
    if ($NoToast) { return }
    try {
        [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
        $template = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent(
            [Windows.UI.Notifications.ToastTemplateType]::ToastText02)
        $texts = $template.GetElementsByTagName('text')
        $texts.Item(0).AppendChild($template.CreateTextNode($title)) | Out-Null
        $texts.Item(1).AppendChild($template.CreateTextNode($body)) | Out-Null
        $appId = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
        [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show(
            [Windows.UI.Notifications.ToastNotification]::new($template))
    } catch {
        Write-Log ("toast failed: " + $_.Exception.Message)
    }
}

Write-Log "job $Job start (python: $Python)"
$status = 0
if (-not (Test-Path $Python)) {
    Write-Log "python not found"
    $status = 9
} else {
    switch ($Job) {
        'daily' {
            # daily_ops has its own trading-day gate and exits 0 on a closed day.
            $status = Invoke-Py @('-B', '-m', 'tools.daily_ops', '--accounts', 'paper')
        }
        'backup' {
            $gate = Test-TradingDay
            if ($gate -eq 3) { Write-Log 'market closed; nothing to do'; $status = 0 }
            elseif ($gate -ne 0) { $status = $gate }
            else { $status = Invoke-Py @('-B', '-m', 'tools.backup') }
        }
        'e1' {
            $gate = Test-TradingDay
            if ($gate -eq 3) { Write-Log 'market closed; nothing to do'; $status = 0 }
            elseif ($gate -ne 0) { $status = $gate }
            else {
                # forward_panel exits 0 (complete), 1 (built, some codes missing -- 601059 has been a
                # known gap since 2026-09; the recorder itself refuses a panel under 90% coverage) or
                # 2 (coverage too low, nothing built).  Only 2 stops the chain.  Sina throttled the
                # evening captures of 2026-12-01..03 into 2/12/36 ready codes, so a low-coverage
                # capture is retried once after a pause before the day is given up.
                $began = Get-Date
                $status = Invoke-Py @('-B', '-m', 'tools.forward_panel', '--end', $Today)
                # Retry only a capture that failed fast (circuit tripped early); one that used its
                # whole 90-minute budget would not fit a second attempt inside the 2-hour task limit.
                if ($status -eq 2 -and ((Get-Date) - $began).TotalMinutes -lt 30) {
                    Write-Log 'capture coverage too low; retrying once in 10 minutes'
                    Start-Sleep -Seconds 600
                    $status = Invoke-Py @('-B', '-m', 'tools.forward_panel', '--end', $Today)
                }
                if ($status -eq 1) { Write-Log 'panel built with some codes missing; recording anyway' }
                if ($status -eq 0 -or $status -eq 1) { $status = Invoke-Py @('-B', '-m', 'tools.shadow_run') }
            }
        }
    }
}

"{0}`t{1}`t{2}" -f (Get-Date -Format 's'), $Job, $status | Out-File -FilePath $History -Append -Encoding utf8
if ($status -ne 0) {
    Show-Failure "A-share job '$Job' failed (exit $status)" "See logs\jobs\$Job\$Today.log"
}
Write-Log "job $Job end, status $status"
exit $status
