param([switch]$ProbeOnly)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Definition
$databasePath = Join-Path $projectRoot "data\mediconnect_real_demo.db"
if (-not (Test-Path -LiteralPath $databasePath -PathType Leaf)) {
    Write-Error "Real Hospital Demo database not found: $databasePath"
    exit 1
}

$resolvedDatabasePath = (Resolve-Path -LiteralPath $databasePath).Path
$hadPreviousDatabase = Test-Path Env:MEDICONNECT_DB_PATH
$previousDatabase = $env:MEDICONNECT_DB_PATH
$previousLocation = Get-Location
$exitCode = 1

try {
    Set-Location -LiteralPath $projectRoot
    $env:MEDICONNECT_DB_PATH = $resolvedDatabasePath
    Write-Host "MediConnect Real Hospital Demo Mode"
    Write-Host "Database: $resolvedDatabasePath"
    if ($ProbeOnly) {
        $exitCode = 0
    }
    else {
        & python app/app.py
        $exitCode = $LASTEXITCODE
    }
}
finally {
    Set-Location -LiteralPath $previousLocation
    if ($hadPreviousDatabase) {
        $env:MEDICONNECT_DB_PATH = $previousDatabase
    }
    else {
        Remove-Item Env:MEDICONNECT_DB_PATH -ErrorAction SilentlyContinue
    }
}

exit $exitCode
