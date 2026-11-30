# 抓一次上电日志：等 COM5 出现（你断电→上电）后读 N 秒，写到 bench/ 下
#
#   pwsh -File tools\capture_boot.ps1 -Name no-card -Seconds 20
param(
    [string]$Port = "COM5",
    [string]$Name = "boot",
    [int]$Seconds = 20,
    [int]$WaitPortSec = 90
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Ports
$repo = Split-Path $PSScriptRoot -Parent
$out = Join-Path $repo ("bench\boot-" + $Name + "-" + (Get-Date).ToString("HHmmss") + ".log")

Write-Host "第一步：等 $Port 消失（请现在拔掉 USB-C 断电，操作完再插上）…"
$end = (Get-Date).AddSeconds($WaitPortSec)
while ([System.IO.Ports.SerialPort]::GetPortNames() -contains $Port) {
    if ((Get-Date) -gt $end) { throw "$Port 在 $WaitPortSec 秒内没有消失（是不是没拔？）" }
    Start-Sleep -Milliseconds 300
}
Write-Host "$Port 已消失，等它重新出现（插上 USB-C）…"
$end = (Get-Date).AddSeconds($WaitPortSec)
while (-not ([System.IO.Ports.SerialPort]::GetPortNames() -contains $Port)) {
    if ((Get-Date) -gt $end) { throw "$Port 在 $WaitPortSec 秒内没有出现" }
    Start-Sleep -Milliseconds 300
}
Write-Host "$Port 出现，开始抓 $Seconds 秒…"

$sp = [System.IO.Ports.SerialPort]::new($Port, 115200, [System.IO.Ports.Parity]::None, 8, [System.IO.Ports.StopBits]::One)
$sp.ReadTimeout = 200
$sb = [System.Text.StringBuilder]::new()
$sp.Open(); $sp.DiscardInBuffer()
$end = (Get-Date).AddSeconds($Seconds)
while ((Get-Date) -lt $end) {
    Start-Sleep -Milliseconds 100
    if ($sp.BytesToRead -gt 0) { [void]$sb.Append($sp.ReadExisting()) }
}
$sp.Close(); $sp.Dispose()

[IO.File]::WriteAllText($out, $sb.ToString(), [Text.Encoding]::UTF8)
Write-Host ("已保存: {0} ({1} 字节)" -f $out, $sb.Length)

Write-Host ""
Write-Host "=== 关键行 ==="
($sb.ToString() -split "`n" | Where-Object { $_ -match 'SD mount|mount failed|model|upload|MMUP|km_open|kernel|T_APP|abort|assert|reboot' } |
    ForEach-Object { $_.TrimEnd() } | Select-Object -First 25)
