param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPy = Join-Path (Split-Path -Parent $ScriptDir) ".venv\Scripts\python.exe"
$PyBin = if (Test-Path $VenvPy) { $VenvPy } else { "python" }
& $PyBin (Join-Path $ScriptDir "run_all_experiments.py") @ExtraArgs
