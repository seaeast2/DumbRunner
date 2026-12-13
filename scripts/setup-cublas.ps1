# Optional Pascal FP32 benchmark backend, installed locally and never on PATH.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$tools = Join-Path $PSScriptRoot '..\.tools'
New-Item -ItemType Directory -Path $tools -Force | Out-Null
# From https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.1.json
$package = 'libcublas-windows-x86_64-12.9.1.4-archive'
$sha = 'd534d98b0b453a98914dbf3adf47d7e84b55037abf02f87466439e1dcef581ed'
$zip = Join-Path $tools "$package.zip"
if (!(Test-Path -LiteralPath $zip)) {
    & curl.exe --fail --location --retry 3 --silent --show-error --continue-at - --output "$zip.part" "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/$package.zip"
    if ($LASTEXITCODE -ne 0) { throw 'Download failed, rerun to resume' }
    if ((Get-FileHash -LiteralPath "$zip.part").Hash -ne $sha) { throw 'Invalid cuBLAS download digest' }
    Move-Item -LiteralPath "$zip.part" -Destination $zip
} elseif ((Get-FileHash -LiteralPath $zip).Hash -ne $sha) {
    throw 'Invalid cuBLAS archive digest'
}
Expand-Archive -LiteralPath $zip -DestinationPath $tools -Force
foreach ($item in 'bin\cublas64_12.dll','bin\cublasLt64_12.dll','include\cublas_v2.h') {
    if (!(Test-Path -LiteralPath (Join-Path (Join-Path $tools $package) $item))) { throw "Missing $item" }
}
Write-Output "Installed optional cuBLAS at $tools\$package"
