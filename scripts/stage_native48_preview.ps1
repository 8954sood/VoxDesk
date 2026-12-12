param(
    [string]$Base = 'D:\VoxDesk\build\v130-flashsr-portable\VoxDesk',
    [string]$Destination = 'E:\VoxDesk\build\VoxDesk-1.3.0-rc.5',
    [string]$Engine = 'E:\VoxDesk\build\v130-native48-target\release\voxdesk-stream.exe'
)
$ErrorActionPreference = "Stop"
$src = Split-Path -Parent $PSScriptRoot
$flag = Join-Path $Destination "preview-local.flag"
if (!(Test-Path -LiteralPath $Destination)) {
    New-Item -ItemType Directory -Path $Destination | Out-Null
    Set-Content -LiteralPath $flag -Value "Local model evaluation only"
    robocopy $Base $Destination /E /XD __pycache__ data /XF SHA256SUMS.txt VoxDesk-Uninstall.exe flashsr.py flashsr_lite.onnx FlashSR-NOTICE.txt /R:1 /W:1 /NFL /NDL /NJH /NJS | Out-Null
    if ($LASTEXITCODE -gt 7) {throw "Unable to copy the base runtime"}
} elseif (!(Test-Path -LiteralPath $flag)) { throw "Existing directory is not a local preview" }
$pkg = Join-Path $Destination 'app\voxdesk'
Copy-Item "$src\voxdesk\*.py" $pkg
Copy-Item "$src\scripts\run.py" "$Destination\app"
Copy-Item -LiteralPath $Engine -Destination $pkg
foreach ($crate in "rustfft-6.4.1","transpose-0.2.2","primal-check-0.3.3","strength_reduce-0.2.4") {
    $dst = "$Destination\licenses\$crate"
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
    Copy-Item "$env:USERPROFILE\.cargo\registry\src\*\$crate\LICENSE-*" $dst
}
# Model caches are populated on request by the application.
Copy-Item "$src\docs\Native48.ko.md" "$Destination\README.ko.md"
$diag = Get-Content -Raw "$Base\Diagnostics.cmd"
$diag.Replace('%LOCALAPPDATA%\VoxDesk\','%~dp0data\') | Set-Content "$Destination\Diagnostics.cmd" -Encoding ascii
$launcher = "@echo off" + [Environment]::NewLine + 'start "" "%~dp0runtime\pythonw.exe" -B "%~dp0app\run.py"'
Set-Content -LiteralPath "$Destination\VoxDesk-1.3.0.cmd" -Value $launcher -Encoding ascii
$sha = Join-Path $Destination "SHA256SUMS.txt"
Get-ChildItem -LiteralPath $Destination -Recurse -File | Where-Object {
    $_.FullName -ne $sha -and !$_.FullName.StartsWith("$Destination\data\",[StringComparison]::OrdinalIgnoreCase)
} | Sort-Object FullName | ForEach-Object {
    $name = $_.FullName.Substring($Destination.Length + 1).Replace('\','/')
    (Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant() + '  ' + $name
} | Set-Content -LiteralPath $sha -Encoding utf8
