# 一条命令：构建 -> 烧录 -> 测量 -> 出表
#
#   pwsh -File tools\pipeline.ps1 -Kind measure -Runs 3     # /bench 8 xN + 出表
#   pwsh -File tools\pipeline.ps1 -Kind standalone          # 只量启动时间
#   pwsh -File tools\pipeline.ps1 -Kind measure -O3         # -O3 对照
#
# 需要：板子在 COM5，且已装 ESP-IDF 环境（脚本内部调 build_firmware.ps1）。
param(
    [ValidateSet('measure', 'standalone')][string]$Kind = 'measure',
    [int]$Runs = 3,
    [int]$Steps = 8,
    [switch]$O3,
    [string]$Port = "COM5"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
$buildArgs = @()
if ($Kind -eq 'measure') { $buildArgs += '-Measure' }
if ($O3) { $buildArgs += '-O3' }

Write-Host "=== build ($Kind$(if ($O3) { ', -O3' } else { '' })) ==="
& pwsh -NoProfile -File (Join-Path $PSScriptRoot 'build_firmware.ps1') @buildArgs
if ($LASTEXITCODE -ne 0) { throw "build failed" }

$bin = Join-Path $repo 'firmware_app\build\minimind_p4.bin'
Write-Host ("image: {0:N0} B  sha256={1}" -f (Get-Item $bin).Length,
    (Get-FileHash $bin -Algorithm SHA256).Hash.ToLower())

if (-not ([System.IO.Ports.SerialPort]::GetPortNames() -contains $Port)) {
    throw "serial port $Port not present; plug the board in"
}

$py = "C:\p4test\vendor\idf_py\python.exe"

if ($Kind -eq 'measure') {
    & pwsh -NoProfile -File (Join-Path $PSScriptRoot 'run_bench.ps1') -Bin $bin -Runs $Runs -Steps $Steps -Port $Port
    exit $LASTEXITCODE
}

# standalone：只量启动时间（无 /bench）
& $py -m esptool --chip esp32p4 -p $Port -b 921600 --before default-reset --after hard-reset write_flash 0x10000 $bin
if ($LASTEXITCODE -ne 0) { throw "flash failed" }
Start-Sleep -Milliseconds 500

$sp = New-Object System.IO.Ports.SerialPort($Port, 115200, [System.IO.Ports.Parity]::None, 8, [System.IO.Ports.StopBits]::One)
$sp.ReadTimeout = 200
$sb = New-Object System.Text.StringBuilder
$sp.Open(); $sp.DiscardInBuffer()
$end = (Get-Date).AddSeconds(20)
while ((Get-Date) -lt $end) {
    if ($sp.BytesToRead -gt 0) { $null = $sb.Append($sp.ReadExisting()) }
    if ($sb.ToString() -match 'T_APP ready=') { break }
    Start-Sleep -Milliseconds 100
}
$sp.Close(); $sp.Dispose()
$log = $sb.ToString()
$out = Join-Path $repo ("bench\boot-pipeline-" + (Get-Date).ToString("yyyyMMdd-HHmm") + ".log")
Set-Content -Path $out -Value $log -Encoding utf8
Write-Host "=== startup ==="
$log -split "`n" | Where-Object { $_ -match 'T_APP |model read done|memplan' } | ForEach-Object { $_.Trim() }
Write-Host ("log: {0}" -f $out)
