# Local x64 LGPL shared build. Does not install codecs or change PATH.
param([switch]$Latest)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$tools = Join-Path $PSScriptRoot '..\.tools'
$sdk = Join-Path $tools 'ffmpeg'
$repo = 'FFmpeg-Builds/FFmpeg-Builds'
$tag = 'autobuild-2026-12-11-12-45'
$file = 'ffmpeg-n8.1.4-18-g22b33bc196-win64-lgpl-shared-8.1.zip'
$sha = 'b1f3e1db6c559c6af2848ff727dbb719cf0a5b91a8b0c62e307ddf89851ef7c5'
# The publisher expires daily builds. Explicitly opt in to their current 8.1
# build if the pinned archive is no longer available and not cached locally.
if ($Latest) {
    $tag = 'latest'
    $file = 'ffmpeg-n8.1-latest-win64-lgpl-shared-8.1.zip'
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$repo/releases/latest"
    $asset = $release.assets | Where-Object { $_.name -eq $file }
    if ($asset.digest -notmatch '^sha256:([0-9a-f]{64})$') { throw 'No FFmpeg 8.1 release digest available' }
    $sha = $Matches[1]
}
New-Item -ItemType Directory -Force -Path $sdk | Out-Null
$zip = Join-Path $tools $file
if (!(Test-Path -LiteralPath $zip) -or (Get-FileHash -LiteralPath $zip).Hash -ne $sha) {
    Write-Host "Downloading $file (SHA256 $sha)"
    Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/$repo/releases/download/$tag/$file" -OutFile $zip
}
if ((Get-FileHash -LiteralPath $zip).Hash -ne $sha) { throw 'FFmpeg SHA256 mismatch' }
tar.exe -xf $zip -C $sdk --strip-components 1
if ($LASTEXITCODE) { throw 'FFmpeg extraction failed' }
& (Join-Path $sdk 'bin\ffmpeg.exe') -hide_banner -version
if ($LASTEXITCODE) { throw 'FFmpeg verification failed' }
