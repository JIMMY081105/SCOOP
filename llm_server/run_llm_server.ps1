param([Parameter(ValueFromRemainingArguments = $true)][string[]]$ServerArgs)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $pythonCommand = if ($env:PYTHON) { $env:PYTHON } else { 'python' }
    & $pythonCommand -m llm_server.server @ServerArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
