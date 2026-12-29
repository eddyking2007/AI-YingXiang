# Run without switches to open the application. -PackageDirectory prepares a
# portable tree for archiving, with the interpreter and wheels for offline use.
[CmdletBinding()]
param(
    [string]$PackageDirectory,
    [switch]$PrepareOnly
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$launcher = Join-Path $root 'Windows启动.bat'
if (-not $PrepareOnly -and -not $PackageDirectory) {
    & $launcher
    exit $LASTEXITCODE
}

& $launcher --prepare-only
if ($LASTEXITCODE -ne 0) { throw 'Windows runtime setup failed.' }
if (-not $PackageDirectory) { return }

$dest = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PackageDirectory)
if (Test-Path -LiteralPath $dest) { throw "Use a new output directory: $dest" }
$portableRuntime = Join-Path $dest 'runtime\win-x64'
$wheelhouse = Join-Path $portableRuntime 'wheels'
[void][System.IO.Directory]::CreateDirectory($wheelhouse)

# Explicit input list. Never package local profiles, photos, recordings, caches
# or third-party model weights alongside the application by accident.
foreach ($name in 'main.py','requirements.txt','Windows启动.bat','LICENSE','README.md','THIRD_PARTY.md','CHANGELOG.md','CONTRIBUTING.md') {
    $source = Join-Path $root $name
    if (Test-Path -LiteralPath $source -PathType Leaf) {
        Copy-Item -LiteralPath $source -Destination $dest
    }
}
foreach ($name in 'studio','tools','assets') {
    $source = Join-Path $root $name
    if (-not (Test-Path -LiteralPath $source -PathType Container)) { continue }
    Get-ChildItem -LiteralPath $source -File | Where-Object {
        ($name -ne 'assets' -and $_.Extension -in '.py', '.ps1') -or
        ($name -eq 'assets' -and $_.Name -in 'Icon.icns', 'preview.png')
    } | ForEach-Object {
        $target = Join-Path $dest ($_.FullName.Substring($root.Length + 1))
        [void][System.IO.Directory]::CreateDirectory((Split-Path -Parent $target))
        Copy-Item -LiteralPath $_.FullName -Destination $target
    }
}

$runtime = Join-Path $root 'runtime\win-x64'
Copy-Item -LiteralPath (Join-Path $runtime 'python311.tar.gz') -Destination $portableRuntime
$python = Join-Path $runtime 'python\python.exe'
# Stage only the pinned detector models and their licenses.
& $python -IB -X utf8 -c "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); from studio import profile_model, mesh_model; assets=Path(sys.argv[2]) / 'assets'; profile_model.bundle(assets); mesh_model.bundle(assets)" $root $dest
if ($LASTEXITCODE) { throw 'Face detector asset verification failed.' }
$options = @()
if (Test-Path -LiteralPath (Join-Path $runtime 'wheels') -PathType Container) {
    $options = @('--no-index', '--find-links', (Join-Path $runtime 'wheels'))
}
& $python -I -B -m pip --isolated --disable-pip-version-check download '--only-binary=:all:' @options --dest $wheelhouse -r (Join-Path $dest 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Windows wheel download failed.' }
Write-Host "Ready to archive: $dest"
