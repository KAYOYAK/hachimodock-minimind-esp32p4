# 一键构建 ESP32-P4 固件（使用本机已安装的 ESP-IDF 6.x + 隔离 Python 环境）
# 用法：powershell -ExecutionPolicy Bypass -File tools\build_firmware.ps1 [-Clean]
param(
    [switch]$Clean, [switch]$Bench, [switch]$Measure, [switch]$SlowBaseline,
    [switch]$RowExpBaseline, [switch]$ReadonlyBench, [switch]$KVFP32, [switch]$O3, [switch]$NoDual, [switch]$NoPie, [switch]$NoKmcO3, [switch]$StackUsage, [switch]$Debug, [switch]$NoUnpack, [switch]$MeasurePet, [switch]$Pipeline, [int]$CtxOverride = 0,
    [switch]$SetTarget,
    [string]$IdfPath = "C:\espidf\esp-idf",
    [string]$IdfPy = "C:\p4test\vendor\idf_py\python.exe",
    [string]$IdfToolsPath = "C:\et"
)

$ErrorActionPreference = "Stop"

$IDF_PATH   = $IdfPath
$IDF_PY     = $IdfPy
$IDF_PY_DIR = Split-Path $IdfPy -Parent
$TOOLS_PATH = $IdfToolsPath
$APP_DIR    = (Resolve-Path (Join-Path $PSScriptRoot "..\firmware_app")).Path

if (-not (Test-Path $IDF_PATH)) { throw "ESP-IDF not found at $IDF_PATH" }
if (-not (Test-Path $IDF_PY))   { throw "isolated Python not found at $IDF_PY" }

$env:IDF_PATH = $IDF_PATH
$env:IDF_TOOLS_PATH = $TOOLS_PATH
$env:IDF_SKIP_CHECK_SUBMODULES = "1"
$env:IDF_PYTHON_CHECK_CONSTRAINTS = "0"
$env:PATH = "$IDF_PY_DIR;$env:PATH"

# activate ESP-IDF environment (sets toolchain paths in this process)
& "$IDF_PATH\export.ps1"

Push-Location $APP_DIR
try {
    if ($Clean) { & idf.py fullclean }
    # sdkconfig is committed as the frozen baseline. `idf.py set-target` regenerates it
    # from sdkconfig.defaults and would silently drop every tuned value, so it is opt-in.
    if ($SetTarget) { & idf.py set-target esp32p4 }
    # Pass every option explicitly. CMake caches -D values, so omitting a switch
    # after a -Measure build would leave KM_MEASURE=ON and quietly produce a
    # measure image when the caller asked for the standalone one.
    $opts = [ordered]@{
        KM_BENCH           = $(if ($Bench)           { "ON" } else { "OFF" })
        KM_MEASURE         = $(if ($Measure)         { "ON" } else { "OFF" })
        KM_NO_O3           = $(if ($O3) { "OFF" } else { "ON" })
        KM_SLOW_BASELINE   = $(if ($SlowBaseline)    { "ON" } else { "OFF" })
        KM_ROWEXP_BASELINE = $(if ($RowExpBaseline)  { "ON" } else { "OFF" })
        KM_READONLY_BENCH  = $(if ($ReadonlyBench)   { "ON" } else { "OFF" })
        KM_KV_FP32         = $(if ($KVFP32)          { "ON" } else { "OFF" })
        KM_SD_PROBE        = $(if ($SDProbe)         { "ON" } else { "OFF" })

        KM_DUAL_GEMV       = $(if ($NoDual) { "OFF" } else { "ON" })
        KM_PIE_GEMV        = $(if ($NoPie) { "OFF" } else { "ON" })
        KM_KMCU_O3         = $(if ($NoKmcO3) { "OFF" } else { "ON" })
        KM_PIE_NOUNPACK    = $(if ($NoUnpack)         { "ON" } else { "OFF" })
        KM_MEASURE_PET     = $(if ($MeasurePet)       { "ON" } else { "OFF" })
        KM_SD_FAST_READ    = "ON"
        KM_STACK_USAGE     = $(if ($StackUsage)       { "ON" } else { "OFF" })
        KM_PIE_PIPELINE    = $(if ($Pipeline)        { "ON" } else { "OFF" })
    }
    $benchArg = @()
    foreach ($k in $opts.Keys) { $benchArg += "-D$k=$($opts[$k])" }
    if ($CtxOverride -gt 0) { $benchArg += "-DKM_CTX_OVERRIDE=$CtxOverride" }

    # -Debug builds into a separate tree with sdkconfig.debug: heap poisoning, stack
    # canaries and UART core dumps make the image slower and larger, so it must never
    # share the measured build directory or its sdkconfig.
    if ($Debug) {
        $benchArg = @("-B", (Join-Path $APP_DIR "build-debug"),
                      "-DSDKCONFIG=$(Join-Path $APP_DIR 'sdkconfig.debug')") + $benchArg
    }
    & idf.py @benchArg build
    if ($LASTEXITCODE -ne 0) { throw "build failed" }
    $outDir = if ($Debug) { "build-debug" } else { "build" }
    Write-Host "BUILD OK: $APP_DIR\$outDir\minimind_p4.bin"
} finally {
    Pop-Location
}
