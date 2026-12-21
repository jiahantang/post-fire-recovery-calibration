$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot\..

$env:PYTHONPATH="$PWD"
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$env:MPLCONFIGDIR="$PWD\.local\mpl"
$env:TEMP=$env:TMP="$PWD\.local\tmp"
New-Item -ItemType Directory -Force .local/tmp,.local/mpl,logs,runs/p5 | Out-Null
function Invoke-ResearchPython {
  & python @args
  if ($LASTEXITCODE -ne 0) { throw "Python command failed: $args" }
}
Invoke-ResearchPython scripts/restore_release.py
Invoke-ResearchPython scripts/50_recal.py
Invoke-ResearchPython scripts/53_censor.py
Invoke-ResearchPython scripts/54_spatial.py
Invoke-ResearchPython scripts/55_tables.py
Get-ChildItem scripts/paper/fig*.py | ForEach-Object { Invoke-ResearchPython $_.FullName }
Invoke-ResearchPython scripts/57_numbers.py
Invoke-ResearchPython -m pytest -q
Invoke-ResearchPython scripts/59_report.py
