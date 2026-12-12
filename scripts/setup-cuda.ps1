# Install only the NVIDIA compiler, headers and runtime locally. No driver changes.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$tools = Join-Path $PSScriptRoot '..\.tools'
$cuda = Join-Path $tools 'cuda'
New-Item -ItemType Directory -Force -Path $cuda | Out-Null
$parts = @(
    @('cuda_nvcc','12.9.86','227b109663b5e57d2718bcabb24a4ba0d9d4e52d958e327dc476f7c28691be85'),
    @('cuda_cudart','12.9.79','179e9c43b0735ffe67207b3da556eb5a0c50f3047961882b7657d3b822d34ef8'),
    @('cuda_cccl','12.9.27','17aaa7c6b8f94a417d8f3261780b7e34b9cbdfab7513bce86768623b06aa28b5')
)
foreach ($part in $parts) {
    $name, $version, $sha = $part
    $package = "$name-windows-x86_64-$version-archive"
    $zip = Join-Path $tools "$package.zip"
    if (!(Test-Path $zip) -or (Get-FileHash -LiteralPath $zip).Hash -ne $sha) {
        Write-Host "Downloading $name $version"
        Invoke-WebRequest -UseBasicParsing -Uri "https://developer.download.nvidia.com/compute/cuda/redist/$name/windows-x86_64/$package.zip" -OutFile $zip
    }
    if ((Get-FileHash -LiteralPath $zip).Hash -ne $sha) { throw "SHA256 mismatch for $name" }
    Expand-Archive -LiteralPath $zip -DestinationPath $tools -Force
    Get-ChildItem -LiteralPath (Join-Path $tools $package) | Copy-Item -Destination $cuda -Recurse -Force
}
& (Join-Path $cuda 'bin\nvcc.exe') --version
