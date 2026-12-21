Set-Location $PSScriptRoot\..
$env:TEMP=$env:TMP="$PWD\.local\tmp"
$env:MAMBA_ROOT_PREFIX="$PWD\.local"
$env:UV_CACHE_DIR="$PWD\.local\uv"
$env:PIP_CACHE_DIR="$PWD\.local\pip"
$py="$PWD\.local\envs\deeprecover\python.exe"
$prefix=Split-Path $py
$uv="$prefix\Library\bin\uv.exe"
$env:PATH="$prefix;$prefix\Library\bin;$prefix\Scripts;$env:PATH"
$env:UV_HTTP_TIMEOUT=300
$env:MPLCONFIGDIR="$PWD\.local\mpl"
$env:XDG_CACHE_HOME="$PWD\.local\cache"
$env:NUMBA_CACHE_DIR="$PWD\.local\numba"
$env:PYTHONNOUSERSITE=1

New-Item -ItemType Directory -Force $env:TEMP | Out-Null
$env:PYTHONUTF8='1'
$env:IPYTHONDIR="$PWD\.local\ipython"
$env:JUPYTER_CONFIG_DIR="$PWD\.local\jupyter"
