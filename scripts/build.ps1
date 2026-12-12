param([switch]$Cuda,[int]$Jobs=3,[switch]$SkipTests,[switch]$Clean,[string]$BuildDir='',
      [switch]$Multimodal,[switch]$Server,[switch]$Encoders,[switch]$Generation)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio C++ tools not found' }
$toolsets = Get-ChildItem (Join-Path $vs 'VC\Tools\MSVC') -Directory | Sort-Object Name -Descending
$vc = $toolsets | Where-Object Name -Like '14.38.*' | Select-Object -First 1
if (!$vc) { $vc = $toolsets[0] }
$kit = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots').KitsRoot10
$sdk = (Get-ChildItem (Join-Path $kit 'Include') -Directory | Where-Object {Test-Path (Join-Path $_.FullName 'um\Windows.h')} | Sort-Object Name -Descending | Select-Object -First 1).Name
$bin = Join-Path $vc.FullName 'bin\Hostx64\x64'
$ninja = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja'
$oldPath, $oldInc, $oldLib = $env:Path, $env:INCLUDE, $env:LIB
try {
    $env:Path = "$bin;$ninja;$kit\bin\$sdk\x64;$oldPath"
    $env:INCLUDE = "$($vc.FullName)\include;$kit\Include\$sdk\ucrt;$kit\Include\$sdk\shared;$kit\Include\$sdk\um;$kit\Include\$sdk\winrt"
    $env:LIB = "$($vc.FullName)\lib\x64;$kit\Lib\$sdk\ucrt\x64;$kit\Lib\$sdk\um\x64"
    $mode = if ($Cuda) { 'cuda' } else { 'cpu' }
    if ($Generation) { $mode += '-generation' }
    elseif ($Multimodal) { $mode += '-media' }
    elseif ($Encoders) { $mode += '-encoders' }
    elseif ($Server) { $mode += '-server' }
    $ko = (Test-Path "$bin\1042") -and !(Test-Path "$bin\1033")
    $build = if ($BuildDir) { $BuildDir } else { Join-Path $root "build\ninja-$mode" }
    cmake -S $root -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DDR_CUDA=$($Cuda.IsPresent)" "-DDR_MSVC_KOREAN=$ko" -DBUILD_TESTING=ON `
        "-DDR_MEDIA=$($Multimodal.IsPresent)" "-DDR_SERVER=$($Server.IsPresent -or $Multimodal.IsPresent)" "-DDR_MODELS=$($Encoders.IsPresent)" "-DDR_GENERATION=$($Generation.IsPresent)"
    if ($LASTEXITCODE) { throw 'CMake configure failed' }
    $extra = @()
    if ($Clean) { $extra += '--clean-first' }
    cmake --build $build --parallel $Jobs @extra
    if ($LASTEXITCODE) { throw 'Build failed' }
    if (!$SkipTests) {
        ctest --test-dir $build --output-on-failure
        if ($LASTEXITCODE) { throw 'Tests failed' }
    }
} finally {
    $env:Path, $env:INCLUDE, $env:LIB = $oldPath, $oldInc, $oldLib
}
