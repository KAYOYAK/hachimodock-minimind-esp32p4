#Requires -Version 7
<#
.SYNOPSIS
  Parse GCC -fstack-usage (.su) files and report the largest stack frames.

.DESCRIPTION
  Reads every *.su file produced by `tools\build_firmware.ps1 -StackUsage`, parses
  "file:line:col:function<TAB>bytes<TAB>qualifier" lines, and prints the top frames
  plus a per-file summary. "dynamic" frames use VLAs/alloca and have no static bound,
  so they are listed separately and should be audited by hand.

.PARAMETER BuildDir
  Build directory that contains the .su files. Defaults to firmware_app\build.

.PARAMETER Top
  How many frames to print per table. Defaults to 20.
#>
[CmdletBinding()]
param(
    [string]$BuildDir = (Join-Path $PSScriptRoot "..\firmware_app\build"),
    [int]$Top = 20
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $BuildDir).Path
$files = Get-ChildItem -LiteralPath $root -Recurse -Filter '*.su' -File
if ($files.Count -eq 0) {
    throw "no .su files under $root - build with -StackUsage first"
}

$rows = foreach ($f in $files) {
    foreach ($line in (Get-Content -LiteralPath $f.FullName)) {
        if ($line -match '^(?<loc>[^\t]+):(?<line>\d+):(?<col>\d+):(?<fn>[^\t]+)\t(?<bytes>\d+)\t(?<qual>\S+)') {
            [pscustomobject]@{
                Function = $Matches.fn
                Bytes    = [int]$Matches.bytes
                Qual     = $Matches.qual
                Where    = "${($f.BaseName)}:$($Matches.line)"
            }
        }
    }
}

if (-not $rows) { throw "no parsable .su lines under $root" }

$staticRows  = $rows | Where-Object { $_.Qual -ne 'dynamic' }
$dynamicRows = $rows | Where-Object { $_.Qual -eq 'dynamic' }

$summary = [pscustomobject]@{
    Files        = $files.Count
    Functions    = $rows.Count
    StaticBytes  = ($staticRows | Measure-Object Bytes -Sum).Sum
    LargestFrame = ($staticRows | Sort-Object Bytes -Descending | Select-Object -First 1).Bytes
    Dynamic      = $dynamicRows.Count
}
$summary | Format-List

"Top $Top static frames (bytes):"
$staticRows | Sort-Object Bytes -Descending | Select-Object -First $Top |
    Format-Table Function, Bytes, Where -AutoSize

if ($dynamicRows.Count -gt 0) {
    "Dynamic frames (VLA/alloca, unbounded - audit by hand):"
    $dynamicRows | Sort-Object Bytes -Descending | Format-Table Function, Bytes, Where -AutoSize
}
