param([Parameter(ValueFromRemainingArguments = $true)][string[]]$ServiceArgs)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $pythonCommand = if ($env:PYTHON) { $env:PYTHON } else { 'python' }
    & $pythonCommand -m scoop_service.server @ServiceArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
