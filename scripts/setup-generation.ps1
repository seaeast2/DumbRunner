# Install only the requested pinned Hugging Face snapshots. Partial files are resumable.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('tts-ko','sd15-dev','skyreels-i2v')][string[]]$Model,
    [string[]]$Component,
    [switch]$VerifyOnly,
    [switch]$PlanOnly
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
function Get-GenerationDigest([string]$FilePath) {
    # Avoid one filesystem read per 4 KiB of a multi-GiB shard on a busy disk.
    $stream = [IO.FileStream]::new($FilePath, [IO.FileMode]::Open, [IO.FileAccess]::Read,
        [IO.FileShare]::Read, 4MB, [IO.FileOptions]::SequentialScan)
    try {
        $sha = [Security.Cryptography.SHA256]::Create()
        try { return [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '') }
        finally { $sha.Dispose() }
    } finally { $stream.Dispose() }
}
foreach ($id in $Model) {
    $path = Join-Path $root "configs/manifests/$id.json"
    $entries = (Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $root 'configs/generation.json') | ConvertFrom-Json).generators
    $entry = $entries.PSObject.Properties.Value | Where-Object id -EQ $id
    if (!$entry -or $entry.path -ne "../models/$id" -or $entry.manifest -ne "manifests/$id.json" -or
        (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $entry.manifest_sha256) {
        throw "Unexpected generator registration or manifest digest for $id"
    }
    $manifest = Get-Content -Raw -Encoding UTF8 -LiteralPath $path | ConvertFrom-Json
    if ($manifest.revision -ne $entry.revision) { throw "Revision mismatch for $id" }
    if ($manifest.revision -cnotmatch '^[a-f0-9]{40}$' -or $manifest.repo -notmatch '^[\w.-]+/[\w.-]+$') {
        throw "Expected a pinned repository for $id"
    }
    $files = $manifest.files
    if ($Component) {
        # Only select existing top-level groups of the pinned manifest.
        $groups = $files | ForEach-Object { $_.path.Split('/')[0] }
        foreach ($part in $Component) {
            if ($part -notin $groups) { throw "Unknown component $part in $id" }
        }
        $files = $files | Where-Object { $_.path.Split('/')[0] -in $Component }
        Write-Output "Partial selection: $($Component -join ', ')"
    }
    $total = ($files | Measure-Object bytes -Sum).Sum
    Write-Output "$id  $($manifest.repo)  $($manifest.revision)  $total bytes  $($manifest.license)"
    $dir = Join-Path $root "models/$id"
    foreach ($file in $files) {
        $name = $file.path
        if ($name -notmatch '^[\w.-]+(/[\w.-]+)*$' -or $name.Split('/') -match '^\.\.?$' -or
            $file.bytes -le 0 -or $file.sha256 -notmatch '^[a-f0-9]{64}$') { throw 'Invalid file manifest' }
        $path = Join-Path $dir $name
        if ($PlanOnly) { Write-Output "$name  $($file.bytes) bytes"; continue }
        $installed = Test-Path -LiteralPath $path -PathType Leaf
        $candidate = $path
        if (!$installed) {
            if ($VerifyOnly) { throw "Missing $path" }
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $path) | Out-Null
            $candidate = "$path.$($file.sha256).partial"
            $url = "https://huggingface.co/$($manifest.repo)/resolve/$($manifest.revision)/$name"
            if (!(Test-Path -LiteralPath $candidate) -or (Get-Item -LiteralPath $candidate).Length -lt $file.bytes) {
                Write-Output "Downloading $name ($($file.bytes) bytes)"
                & curl.exe --proto '=https' --proto-redir '=https' --fail --silent --show-error --location --retry 4 --continue-at - --output $candidate $url
                if ($LASTEXITCODE) { throw "Download interrupted. Rerun to resume $name" }
            }
        }
        if ((Get-Item -LiteralPath $candidate).Length -ne $file.bytes -or
            (Get-GenerationDigest $candidate) -ne $file.sha256) {
            throw "Size or SHA-256 mismatch. Inspect $candidate before retrying."
        }
        if (!$installed) { Move-Item -LiteralPath $candidate -Destination $path }
        Write-Output "Verified $name"
    }
}
