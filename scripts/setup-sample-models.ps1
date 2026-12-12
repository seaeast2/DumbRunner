# Download only the three pinned sample GGUF files. Do not overwrite local weights.
[CmdletBinding()]
param([switch]$VerifyOnly)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = Split-Path -Parent $PSScriptRoot
$config = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $root 'configs/multimodal.json') | ConvertFrom-Json
$dir = Join-Path $root 'models'
if (!$VerifyOnly) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
$files = @(
    @('speech','handy-computer/whisper-tiny-gguf','whisper-tiny-Q8_0.gguf','whisper-tiny-Q8_0.gguf'),
    @('text','unsloth/Qwen3.5-0.8B-GGUF','Qwen3.5-0.8B-Q4_K_M.gguf','Qwen3.5-0.8B-Q4_K_M.gguf'),
    @('vision','unsloth/Qwen3.5-0.8B-GGUF','mmproj-F16.gguf','mmproj-Qwen3.5-0.8B-F16.gguf')
)
foreach ($item in $files) {
    $role, $repo, $remote, $name = $item
    $entry = $config.$role
    if ($entry.revision -notmatch '^[a-f0-9]{40}$' -or $entry.sha256 -notmatch '^[a-f0-9]{64}$' -or $entry.path -ne "../models/$name") {
        throw "Expected the sample $role registration in configs/multimodal.json."
    }
    $path = Join-Path $dir $name
    if (Test-Path -LiteralPath $path) {
        if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $entry.sha256) {
            throw "Existing file failed verification: $path. Check it before replacing it."
        }
    } else {
        if ($VerifyOnly) { throw "Missing $path" }
        $temp = Join-Path $dir ([Guid]::NewGuid().ToString('N')+'.partial')
        $url = "https://huggingface.co/$repo/resolve/$($entry.revision)/$remote"
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $temp
        if ((Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash -ne $entry.sha256) {
            throw "Downloaded file failed verification: $temp"
        }
        Move-Item -LiteralPath $temp -Destination $path
    }
    Write-Output "Verified $name $($entry.sha256)"
}
