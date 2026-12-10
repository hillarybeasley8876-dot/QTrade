param([string] $MarketInterpreter = 'python', [string] $NativeInterpreter = 'python')
$ErrorActionPreference = 'Stop'
$env:LIVE_TRADING_ENABLED = 'false'
$marketPython = $MarketInterpreter
$nativePython = $NativeInterpreter
Push-Location -LiteralPath $PSScriptRoot
try {
    & $marketPython -B forward_etf.py paper --observe-only
    $todayStatus = $LASTEXITCODE
    & $marketPython -B reconcile_paper.py paper --observe
    if ($LASTEXITCODE -ne 0) { throw "Prior market evidence is still awaiting reconciliation ($LASTEXITCODE)" }
    & $nativePython -B -c 'import sys,runpy; sys.path.insert(0,"."); runpy.run_module("reconcile_paper",run_name="__main__")' paper
    if ($LASTEXITCODE -ne 0) { throw "Prior PAPER settlement still needs reconciliation ($LASTEXITCODE)" }
    if ($todayStatus -ne 0) { throw "Current market source validation failed ($todayStatus)" }
    & $nativePython -B -c 'import sys,runpy; sys.path.insert(0,"."); runpy.run_module("forward_etf",run_name="__main__")' paper
    if ($LASTEXITCODE -ne 0) { throw "PAPER advance failed ($LASTEXITCODE)" }
    & $marketPython -B paper_reference.py paper
    if ($LASTEXITCODE -ne 0) { throw "Reference readback failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
