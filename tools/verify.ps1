# 正确性 + 性能回归：一条命令挡住"变快但算错"的改动
#
#   pwsh -File tools\verify.ps1                 # 测量版：双核 CE + core1 速度
#   pwsh -File tools\verify.ps1 -Runs 3
#
# 判据：
#   1) /pplc 1 与 /pplc 0 的 CE 必须都等于期望值（默认 6.660668），否则 FAIL；
#   2) /benchc 1 8 取中位数，记录在案（不设硬门槛，只报数并归档）。
#
# 这条脚本存在的理由：曾经出现过"/bench 速度正常、但生产路径因数据竞争算错"的情况，
# 而当时所有 CE 都在 core0 验，测不出来。CE 必须同时在两个核上验。
param(
    [string]$Port = "COM5",
    [int]$Runs = 5,
    [string]$CEExpected = "6.660668",
    [double]$BenchMaxMs = 0      # >0 时作为速度上限判据；0 表示只记录
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Ports
$repo = Split-Path $PSScriptRoot -Parent

Write-Host "=== build (measure) ==="
& pwsh -NoProfile -File (Join-Path $PSScriptRoot 'build_firmware.ps1') -Measure
if ($LASTEXITCODE -ne 0) { throw "build failed" }
$bin = Join-Path $repo 'firmware_app\build\minimind_p4.bin'
Write-Host ("image: {0:N0} B" -f (Get-Item $bin).Length)

if (-not ([System.IO.Ports.SerialPort]::GetPortNames() -contains $Port)) {
    throw "serial port $Port not present; plug the board in"
}

Write-Host "=== flash ==="
$py = "C:\p4test\vendor\idf_py\python.exe"
& $py -m esptool --chip esp32p4 -p $Port -b 921600 --before default-reset --after hard-reset `
    write_flash 0x10000 $bin
if ($LASTEXITCODE -ne 0) { throw "flash failed" }
Start-Sleep -Milliseconds 800

$sp = [System.IO.Ports.SerialPort]::new($Port, 115200, [System.IO.Ports.Parity]::None, 8, [System.IO.Ports.StopBits]::One)
$sp.ReadTimeout = 200
$sb = [System.Text.StringBuilder]::new()
$sp.Open(); $sp.DiscardInBuffer()

function Wait-For([string]$pattern, [int]$seconds) {
    $end = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $end) {
        Start-Sleep -Milliseconds 200
        if ($sp.BytesToRead -gt 0) { [void]$sb.Append($sp.ReadExisting()) }
        if ($sb.ToString() -match $pattern) { return $true }
    }
    return $false
}

function Send-Cmd([string]$cmd) {
    $b = [Text.Encoding]::ASCII.GetBytes($cmd + "`n")
    $sp.Write($b, 0, $b.Length)
}

if (-not (Wait-For 'MEASURE MODE' 45)) { $sp.Close(); throw "console did not come up" }
Start-Sleep -Milliseconds 500

$results = [ordered]@{}

foreach ($core in 1, 0) {
    $before = ([regex]::Matches($sb.ToString(), 'CE mean')).Count
    Send-Cmd "/pplc $core"
    $end = (Get-Date).AddSeconds(180)
    while ((Get-Date) -lt $end) {
        Start-Sleep -Milliseconds 300
        if ($sp.BytesToRead -gt 0) { [void]$sb.Append($sp.ReadExisting()) }
        if (([regex]::Matches($sb.ToString(), 'CE mean')).Count -gt $before) { break }
    }
    $m = [regex]::Matches($sb.ToString(), 'CE mean ce=([0-9.]+)')
    $ce = if ($m.Count -gt 0) { $m[$m.Count - 1].Groups[1].Value } else { "missing" }
    $results["ce_core$core"] = $ce
}

$pattern = 'bench: 8 steps in [0-9.]+ ms => ([0-9.]+) ms/token'
function Invoke-Bench([string]$tag) {
    $before = [regex]::Matches($sb.ToString(), $pattern).Count
    Send-Cmd "/benchc 1 8"
    $end = (Get-Date).AddSeconds(60)
    while ((Get-Date) -lt $end) {
        Start-Sleep -Milliseconds 200
        if ($sp.BytesToRead -gt 0) { [void]$sb.Append($sp.ReadExisting()) }
        if ([regex]::Matches($sb.ToString(), $pattern).Count -gt $before) { break }
    }
    $m = [regex]::Matches($sb.ToString(), $pattern)
    if ($m.Count -gt $before) {
        $v = [double]$m[$before].Groups[1].Value
        Write-Host ("  bench[{0}] = {1:N2} ms/token" -f $tag, $v)
        return $v
    }
    Write-Host ("  bench[{0}] = missing" -f $tag)
    return $null
}

[void](Invoke-Bench "warmup")   # 首跑受冷缓存影响，丢弃
$benches = @()
for ($i = 1; $i -le $Runs; $i++) {
    $v = Invoke-Bench $i
    if ($null -ne $v) { $benches += $v }
}

$sp.Close(); $sp.Dispose()

$logDir = Join-Path $repo 'bench'
$logPath = Join-Path $logDir ("verify-" + (Get-Date).ToString("yyyyMMdd-HHmmss") + ".log")
[IO.File]::WriteAllText($logPath, $sb.ToString(), [Text.Encoding]::UTF8)

Write-Host ""
Write-Host "=== results ==="
foreach ($k in $results.Keys) { Write-Host ("{0,-10} = {1}" -f $k, $results[$k]) }
$median = if ($benches.Count -gt 0) { ($benches | Sort-Object)[[int]($benches.Count / 2)] } else { 0 }
Write-Host ("bench_ms   = {0:N2} (n={1})" -f $median, $benches.Count)
Write-Host "log        = $logPath"

$fail = @()
foreach ($k in $results.Keys) {
    if ($results[$k] -ne $CEExpected) { $fail += "$k expected $CEExpected, got $($results[$k])" }
}
if ($BenchMaxMs -gt 0 -and ($median -eq 0 -or $median -gt $BenchMaxMs)) {
    $fail += "bench median $median exceeds $BenchMaxMs ms"
}

if ($fail.Count -gt 0) {
    Write-Host ""
    Write-Host "VERDICT: FAIL" -ForegroundColor Red
    foreach ($f in $fail) { Write-Host "  - $f" }
    exit 1
}
Write-Host ""
Write-Host "VERDICT: PASS (CE identical on both cores)" -ForegroundColor Green
exit 0
