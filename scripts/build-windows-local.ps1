<#
.SYNOPSIS
    Builds the Reasonix Studio Windows installer (and portable zip) from this tree.

.DESCRIPTION
    The same sequence the release workflow runs for a Windows leg, without the
    signing stages: the SPA, the Go kernel the shell spawns, the unpacked bundle,
    an architecture check on every PE image, then NSIS and the portable zip.

    Output lands in dist/, named the way studio-manifest and the updater read
    artifact names (GOARCH: amd64 / arm64).

    Run from anywhere; the tree is located from this script's own path.

.PARAMETER Version
    The version the shell and the kernel report. Defaults to the highest version
    named by release-notes/studio/*.md. package.json carries 0.0.0 in the tree, so
    a build without this injects a version that ranks behind every release.

.PARAMETER Architecture
    GOARCH to build for. The host is the default; arm64 needs a machine whose Go
    and Electron can cross-build (both do), and the NSIS packer is given the BCJ
    filter the release applies to arm64.

.PARAMETER PnpmCjs
    Path to a pnpm 10 bin/pnpm.cjs. The lockfiles are pnpm 10 (lockfileVersion
    9.0) and pnpm 11+ no longer reads the pnpm.overrides field in package.json,
    so a newer pnpm refuses the frozen install. Resolution order: this parameter,
    REASONIX_PNPM_CJS, a pnpm 10 on PATH, then the copy a previous run installed
    under %LOCALAPPDATA%\reasonix-build-tools\pnpm10.

.PARAMETER ElectronMirror
    Mirror for the Electron distribution. Defaults to ELECTRON_MIRROR already in
    the environment. Set to https://npmmirror.com/mirrors/electron/ on a network
    where GitHub's release CDN is slow.

.PARAMETER BuilderBinariesMirror
    Mirror for electron-builder's own binaries (NSIS, winCodeSign). Defaults to
    ELECTRON_BUILDER_BINARIES_MIRROR.

.PARAMETER CuaReleaseBase
    Base URL the pinned CUA driver archive is fetched from, without the trailing
    tag. Defaults to REASONIX_CUA_RELEASE_BASE. The archive is cached under
    %TEMP%\reasonix-cua-cache and only re-fetched when it stops matching the
    SHA-256 pin in internal/platform/computer/cua-driver.lock.json.

.EXAMPLE
    ./scripts/build-windows-local.ps1 -Version 2.61.0

.EXAMPLE
    $env:ELECTRON_MIRROR = "https://npmmirror.com/mirrors/electron/"
    ./scripts/build-windows-local.ps1 -Architecture arm64
#>
[CmdletBinding()]
param(
    [string]$Version,
    [ValidateSet("amd64", "arm64")]
    [string]$Architecture = "amd64",
    [string]$PnpmCjs,
    [string]$ElectronMirror,
    [string]$BuilderBinariesMirror,
    [string]$CuaReleaseBase,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
# Created here so Assert-Exit can read it before the first native call.
$LASTEXITCODE = 0

$root = Split-Path -Parent $PSScriptRoot
$node = (Get-Command node -ErrorAction SilentlyContinue)
if (-not $node) { throw "node is not on PATH; Node 24 or newer is required" }

# --- inputs -----------------------------------------------------------------

if (-not $Version) {
    $notes = Get-ChildItem (Join-Path $root "release-notes/studio") -Filter "*.md" -File |
        ForEach-Object { $_.BaseName } |
        Where-Object { $_ -match '^\d+\.\d+\.\d+$' } |
        Sort-Object { [version]$_ }
    if (-not $notes) { throw "no release notes to take a version from; pass -Version" }
    $Version = $notes[-1]
}
if ($Version -notmatch '^\d+\.\d+\.\d+([.-][0-9A-Za-z.-]+)?$') {
    throw "version '$Version' is not a semver the NSIS installer can name"
}

if ($Architecture -eq "arm64") { $ebArch = "arm64"; $unpacked = "win-arm64-unpacked" }
else { $ebArch = "x64"; $unpacked = "win-unpacked" }

$script:PnpmCjs = $null
$candidates = @()
if ($PnpmCjs) { $candidates += $PnpmCjs }
if ($env:REASONIX_PNPM_CJS) { $candidates += $env:REASONIX_PNPM_CJS }
if ($env:LOCALAPPDATA) { $candidates += (Join-Path $env:LOCALAPPDATA "reasonix-build-tools\pnpm10\node_modules\pnpm\bin\pnpm.cjs") }
foreach ($candidate in $candidates) {
    if (Test-Path -LiteralPath $candidate) { $script:PnpmCjs = (Resolve-Path -LiteralPath $candidate).Path; break }
}
if (-not $script:PnpmCjs) {
    $pnpm = Get-Command pnpm -ErrorAction SilentlyContinue
    if (-not $pnpm) { throw "pnpm is not on PATH. Install pnpm 10 (npm install -g pnpm@10) or pass -PnpmCjs <path to bin/pnpm.cjs>" }
    $pnpmMajor = (& pnpm --version).Split(".")[0]
    if ($pnpmMajor -ne "10") {
        throw "pnpm $(& pnpm --version) is on PATH but the lockfiles need pnpm 10. Install pnpm 10 (npm install -g pnpm@10) or pass -PnpmCjs <path to bin/pnpm.cjs>; pnpm 11+ moved pnpm.overrides out of package.json, so it refuses --frozen-lockfile"
    }
}

if ($ElectronMirror) { $env:ELECTRON_MIRROR = $ElectronMirror }
if ($BuilderBinariesMirror) { $env:ELECTRON_BUILDER_BINARIES_MIRROR = $BuilderBinariesMirror }
if ($CuaReleaseBase) { $env:REASONIX_CUA_RELEASE_BASE = $CuaReleaseBase }
if ($Architecture -eq "arm64") { $env:ELECTRON_BUILDER_7Z_FILTER = "BCJ" }

# --- helpers ----------------------------------------------------------------

function Assert-Exit {
    param([string]$What)
    if ($LASTEXITCODE -ne 0) { throw "$What failed with exit code $LASTEXITCODE" }
}

# Windows PowerShell treats anything a native program writes to stderr as a
# terminating error while $ErrorActionPreference is Stop, and both pnpm and vite
# report ordinary warnings that way. The exit code is the signal here.
function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Exe @Arguments } finally { $ErrorActionPreference = $previous }
}

# pnpm 10 as a script under node needs no shell shim; a pnpm.cmd on PATH does.
# Both are invoked through an argument array, because PowerShell splits a bare
# -c.extraMetadata.version=... token and electron-builder then reads it as a
# config file name.
function Invoke-Pnpm {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$CommandArgs)
    Write-Host "  pnpm $($CommandArgs -join ' ')" -ForegroundColor DarkGray
    if ($script:PnpmCjs) { Invoke-Native -Exe $node.Source -Arguments (@($script:PnpmCjs) + $CommandArgs) }
    else { Invoke-Native -Exe "pnpm" -Arguments $CommandArgs }
    Assert-Exit "pnpm $($CommandArgs -join ' ')"
}

function Invoke-ElectronBuilder {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$BuilderArgs)
    Write-Host "  electron-builder $($BuilderArgs -join ' ')" -ForegroundColor DarkGray
    $prefix = if ($script:PnpmCjs) { @($script:PnpmCjs, "exec", "electron-builder") } else { @("exec", "electron-builder") }
    if ($script:PnpmCjs) { Invoke-Native -Exe $node.Source -Arguments ($prefix + $BuilderArgs) }
    else { Invoke-Native -Exe "pnpm" -Arguments ($prefix + $BuilderArgs) }
    Assert-Exit "electron-builder $($BuilderArgs -join ' ')"
}

$versionFlag = "-c.extraMetadata.version=$Version"
$dist = Join-Path $root "dist"
$zipOut = Join-Path $root "dist-zip"
$zipSrc = Join-Path $root "zip-src"

# --- build ------------------------------------------------------------------

Write-Host "Reasonix Studio $Version ($Architecture)" -ForegroundColor Cyan

Write-Host "[1/5] SPA" -ForegroundColor Cyan
Push-Location (Join-Path $root "desktop/frontend-next")
try {
    if (-not $SkipInstall) { Invoke-Pnpm install --frozen-lockfile }
    Invoke-Pnpm build
} finally { Pop-Location }

Write-Host "[2/5] kernel + CUA driver" -ForegroundColor Cyan
Push-Location (Join-Path $root "desktop/electron")
try {
    if (-not $SkipInstall) { Invoke-Pnpm install --frozen-lockfile }
    $env:REASONIX_VERSION = $Version
    $env:REASONIX_GOARCH = $Architecture
    Invoke-Pnpm run build:host
} finally { Pop-Location }

Write-Host "[3/5] unpacked bundle" -ForegroundColor Cyan
Push-Location (Join-Path $root "desktop/electron")
try {
    Invoke-ElectronBuilder --dir "--$ebArch" $versionFlag
} finally { Pop-Location }

Write-Host "[4/5] every PE image is $Architecture" -ForegroundColor Cyan
Invoke-Native -Exe $node.Source -Arguments @((Join-Path $root "desktop/electron/packaging/pe.js"), (Join-Path $dist $unpacked), $Architecture)
Assert-Exit "the PE architecture check"

Write-Host "[5/5] installer and portable zip" -ForegroundColor Cyan
Remove-Item -Recurse -Force $zipSrc, $zipOut -ErrorAction SilentlyContinue
# NSIS writes elevate.exe into the tree it packs, so the zip is packed from its
# own copy, taken before the installer runs.
Copy-Item -Recurse (Join-Path $dist $unpacked) $zipSrc
Push-Location (Join-Path $root "desktop/electron")
try {
    Invoke-ElectronBuilder --prepackaged (Join-Path $dist $unpacked) --win nsis "--$ebArch" $versionFlag
    Invoke-ElectronBuilder --prepackaged $zipSrc --win zip "--$ebArch" $versionFlag "-c.directories.output=$zipOut"
} finally { Pop-Location }

$zip = Get-ChildItem $zipOut -Filter "ReasonixStudio-windows-*.zip" -File | Select-Object -First 1
if (-not $zip) { throw "no portable zip was produced in $zipOut" }
Move-Item $zip.FullName (Join-Path $dist $zip.Name) -Force
Remove-Item -Recurse -Force $zipSrc, $zipOut -ErrorAction SilentlyContinue

$installer = Get-ChildItem $dist -Filter "ReasonixStudio-windows-$Architecture-installer.exe" -File | Select-Object -First 1
if (-not $installer) { throw "no installer was produced for $Architecture in $dist" }

Write-Host ""
Write-Host "Artifacts:" -ForegroundColor Green
foreach ($path in @($installer.FullName, (Join-Path $dist $zip.Name))) {
    $item = Get-Item -LiteralPath $path
    "{0}  {1,12:N0} bytes  {2}" -f (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash, $item.Length, $item.FullName
}

# The script reached its artifacts, so the run succeeded: a non-zero code left over
# from a native step (electron-builder's zip leg sets one) must not read as failure.
exit 0
