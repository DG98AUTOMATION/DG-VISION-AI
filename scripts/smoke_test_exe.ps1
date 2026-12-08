param(
    [string]$ExePath = "dist/DG-Vision-Studio-AI/DG-Vision-Studio-AI.exe",
    [int]$TimeoutSeconds = 30
)

$ErrorActionPreference = "Stop"
$resolvedExe = (Resolve-Path $ExePath).Path
$report = Join-Path $env:RUNNER_TEMP "dg-vision-smoke-report.json"
if (Test-Path $report) { Remove-Item $report -Force }

$env:DG_VISION_SMOKE_REPORT = $report
$env:QT_QPA_PLATFORM = "offscreen"

Write-Host "Launching packaged application: $resolvedExe"
$process = Start-Process -FilePath $resolvedExe -ArgumentList "--smoke-test" -PassThru
try {
    if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
        $process.Kill()
        throw "Smoke test timed out after $TimeoutSeconds seconds."
    }
    if ($process.ExitCode -ne 0) {
        throw "Application exited with code $($process.ExitCode)."
    }
    if (-not (Test-Path $report)) {
        throw "Smoke-test report was not created."
    }

    $result = Get-Content $report -Raw | ConvertFrom-Json
    if ($result.status -ne "passed") {
        throw "Smoke test reported failure: $($result | ConvertTo-Json -Depth 8)"
    }
    if (-not $result.checks.window_visible -or -not $result.checks.central_widget_created) {
        throw "The main window did not pass visibility/initialization checks."
    }

    Write-Host "PASS: EXE launched, initialized the main window, and exited cleanly."
    Write-Host ($result | ConvertTo-Json -Depth 8)
}
finally {
    Remove-Item Env:DG_VISION_SMOKE_REPORT -ErrorAction SilentlyContinue
    Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
}
