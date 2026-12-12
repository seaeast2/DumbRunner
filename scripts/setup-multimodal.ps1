param([switch]$HeadersOnly)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$dir=New-Item -ItemType Directory -Path (Join-Path $root '.tools/include') -Force
function Install-DumbRunnerHeader([string]$File,[string]$Url,[string]$Sha256) {
    $dest=Join-Path $dir.FullName $File
    if (Test-Path -LiteralPath $dest) {
        if ((Get-FileHash -LiteralPath $dest).Hash -eq $Sha256) { return }
        throw "Existing $dest has a different hash. Check the file before replacing it."
    }
    $tmp=Join-Path $dir.FullName ([Guid]::NewGuid().ToString('N')+'.partial')
    Invoke-WebRequest -Uri $Url -OutFile $tmp -UseBasicParsing
    if ((Get-FileHash -LiteralPath $tmp).Hash -ne $Sha256) { throw "Bad SHA256 for $File" }
    Move-Item -LiteralPath $tmp -Destination $dest
}
Install-DumbRunnerHeader 'json.hpp' 'https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp' 'AAF127C04CB31C406E5B04A63F1AE89369FCCDE6D8FA7CDDA1ED4F32DFC5DE63'
Install-DumbRunnerHeader 'httplib.h' 'https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.70.0/httplib.h' 'AFEEDAF2711C84793BFD09C9A20ABF1B67747163F9B0BE72F860E93DE8DDBA55'
if (!$HeadersOnly) { & (Join-Path $PSScriptRoot 'setup-ffmpeg.ps1') }
