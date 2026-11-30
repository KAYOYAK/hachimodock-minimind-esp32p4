# 烧一版固件 -> 等 measure 模式 -> 连跑 /bench -> 存日志 -> 出表
#
# 用法：
#   pwsh -File tools\run_bench.ps1 -Bin artifacts\fw_measure_o3.bin -Runs 5
#   pwsh -File tools\run_bench.ps1 -Bin <bin> -Steps 32 -Runs 3
#   pwsh -File tools\run_bench.ps1 -Bin <bin> -NoFlash        # 板上已是这版
#
# 注意：本脚本写于板子不在场时，尚未在真机验证（见 docs/BASELINE-RUNBOOK.md §5）。
param(
    [Parameter(Mandatory = $true)][string]$Bin,
    [string]$Port = "COM5",
    [int]$Runs = 5,
    [int]$Steps = 8,
    [int]$Baud = 115200,
    [int]$BootTimeoutSec = 120,
    [switch]$NoFlash,
    [string]$IdfPy = "C:\p4test\vendor\idf_py\python.exe"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
$benchDir = Join-Path $repo "bench"
New-Item -ItemType Directory -Path $benchDir -Force | Out-Null

$Bin = (Resolve-Path $Bin).Path
$info = Get-Item $Bin
$sha = (Get-FileHash $Bin -Algorithm SHA256).Hash.ToLower()
Write-Host ("bin   : {0}" -f $Bin)
Write-Host ("size  : {0:N0} B   sha256: {1}" -f $info.Length, $sha)

# --- fail before touching anything if the board is not on the bus ---
$present = [System.IO.Ports.SerialPort]::GetPortNames()
if ($present -notcontains $Port) {
    throw ("serial port {0} not present (found: {1}). Plug the USB-C cable / power the board." -f $Port, (($present -join ', ')))
}

# --- record before touching the board ---
$hist = Join-Path $benchDir "flash-history.csv"
if (-not (Test-Path $hist)) {
    Set-Content -Path $hist -Value "timestamp,port,bin_bytes,sha256,source,status" -Encoding utf8
}
$stamp = (Get-Date).ToString("yyyy-MM-ddTHH:mm:sszzz")
Add-Content -Path $hist -Encoding utf8 -Value ("{0},{1},{2},{3},{4},{5}" -f $stamp, $Port, $info.Length, $sha, (Split-Path $Bin -Leaf), "pending")

# --- flash (app partition only) ---
if (-not $NoFlash) {
    if (-not (Test-Path $IdfPy)) { throw "python not found: $IdfPy" }
    Write-Host "flashing 0x10000 ..."
    & $IdfPy -m esptool --chip esp32p4 -p $Port -b 921600 --before default-reset --after hard-reset write_flash 0x10000 $Bin
    if ($LASTEXITCODE -ne 0) {
        $rows = Get-Content $hist
        $rows[$rows.Count - 1] = $rows[$rows.Count - 1] -replace ',pending$', ',flash-failed'
        Set-Content -Path $hist -Value $rows -Encoding utf8
        throw "flash failed (esptool exit $LASTEXITCODE)"
    }
    Start-Sleep -Seconds 2
}

# --- open console and wait for measure prompt ---
$sp = New-Object System.IO.Ports.SerialPort($Port, $Baud, [System.IO.Ports.Parity]::None, 8, [System.IO.Ports.StopBits]::One)
$sp.ReadTimeout = 250
$log = New-Object System.Text.StringBuilder
$null = $log.Append("")

try {
    $sp.Open()
    $sp.DiscardInBuffer()
    Write-Host ("waiting for measure prompt on {0} (<= {1}s) ..." -f $Port, $BootTimeoutSec)
    $deadline = (Get-Date).AddSeconds($BootTimeoutSec)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        if ($sp.BytesToRead -gt 0) {
            $null = $log.Append($sp.ReadExisting())
        }
        if ($log.ToString() -match 'M> ') { $ready = $true; break }
        Start-Sleep -Milliseconds 100
    }
    $text = $log.ToString()
    if ($text -match 'MMUP1') { throw "board entered UPLOAD mode: SD card or model.kmcu missing" }
    if (-not $ready) {
        throw ("no measure prompt in {0}s. Last output:`n{1}" -f $BootTimeoutSec, $text.Substring([Math]::Max(0, $text.Length - 800)))
    }
    Write-Host "measure prompt ok"

    # --- run /bench ---
    for ($i = 1; $i -le $Runs; $i++) {
        $before = ([regex]::Matches($log.ToString(), 'bench:')).Count
        $cmd = "/bench $Steps`n"
        $bytes = [Text.Encoding]::ASCII.GetBytes($cmd)
        $sp.Write($bytes, 0, $bytes.Length)
        Write-Host ("run {0}/{1}: sent '/bench {2}'" -f $i, $Runs, $Steps)

        $perRun = 2   # each run prints "bench: N steps ..." and "bench: gemv=..."
        $runDeadline = (Get-Date).AddSeconds($Steps * 2.5 + 20)
        while ((Get-Date) -lt $runDeadline) {
            if ($sp.BytesToRead -gt 0) { $null = $log.Append($sp.ReadExisting()) }
            $now = ([regex]::Matches($log.ToString(), 'bench:')).Count
            if ($now -ge $before + $perRun) { break }
            Start-Sleep -Milliseconds 100
        }
        $after = ([regex]::Matches($log.ToString(), 'bench:')).Count
        if ($after -lt $before + $perRun) {
            Write-Warning ("run {0}: expected {1} bench lines, saw {2}" -f $i, $perRun, ($after - $before))
        }
    }

    # drain a little tail
    Start-Sleep -Milliseconds 500
    if ($sp.BytesToRead -gt 0) { $null = $log.Append($sp.ReadExisting()) }
}
finally {
    if ($sp.IsOpen) { $sp.Close() }
    $sp.Dispose()
}

# --- save log ---
$tag = [IO.Path]::GetFileNameWithoutExtension($Bin)
$outLog = Join-Path $benchDir ("bench-{0}-{1}.log" -f $tag, (Get-Date).ToString("yyyyMMdd-HHmm"))
Set-Content -Path $outLog -Value $log.ToString() -Encoding utf8
Write-Host ("log   : {0}" -f $outLog)

# --- summarise ---
$py = "C:\Users\XSZ20\AppData\Local\Python\bin\python.exe"
if (-not (Test-Path $py)) { $py = $IdfPy }
& $py (Join-Path $PSScriptRoot "bench_report.py") $outLog --label $tag

$rows = Get-Content $hist
$rows[$rows.Count - 1] = $rows[$rows.Count - 1] -replace ',pending$', ',bench-ok'
Set-Content -Path $hist -Value $rows -Encoding utf8
Write-Host "flash-history: bench-ok"
