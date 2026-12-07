[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $LlamaSource,
    [Parameter(Mandatory)] [string] $BuildDir,
    [Parameter(Mandatory)] [string] $Ndk,
    [string] $Model,
    [string] $Results,
    [switch] $Profile
)

$ErrorActionPreference = 'Stop'
function Run-Native {
    param([string] $Program, [string[]] $Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE"
    }
}

$toolchain = Join-Path $Ndk 'build/cmake/android.toolchain.cmake'
Run-Native cmake @(
    '-S', $PSScriptRoot, '-B', $BuildDir, '-G', 'Ninja',
    "-DCMAKE_TOOLCHAIN_FILE=$toolchain", '-DANDROID_ABI=arm64-v8a',
    '-DANDROID_PLATFORM=android-28', '-DCMAKE_BUILD_TYPE=RelWithDebInfo',
    "-DLLAMA_SOURCE=$LlamaSource", '-DGGML_NATIVE=OFF', '-DGGML_OPENMP=OFF',
    '-DGGML_LLAMAFILE=OFF', '-DLLAMA_BUILD_TOOLS=OFF'
)
Run-Native cmake @('--build', $BuildDir, '--target', 'edge-cli', 'q8-kernel-check', '--parallel', '4')

if (!$Model) {
    return
}
if (!$Results) {
    throw 'Specify -Results when deploying to a phone.'
}
New-Item -ItemType Directory -Force -Path $Results | Out-Null
$abi = (& adb shell getprop ro.product.cpu.abi | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or $abi -ne 'arm64-v8a') {
    throw 'Connect an authorized Android arm64-v8a device. Check adb devices -l.'
}
$remote = '/data/local/tmp/edge-course'
Run-Native adb @('shell', 'mkdir', '-p', $remote)
foreach ($binary in 'edge-cli', 'q8-kernel-check') {
    $localBinary = Join-Path $BuildDir $binary
    Run-Native adb @('push', $localBinary, "$remote/$binary")
    Run-Native adb @('shell', 'chmod', '755', "$remote/$binary")
}
Run-Native adb @('push', $Model, "$remote/model.gguf")
Run-Native adb @('shell', 'getprop', 'ro.product.model') | Set-Content -Encoding utf8 (Join-Path $Results 'device.txt')
Run-Native adb @('shell', "$remote/q8-kernel-check 2>&1") |
    Tee-Object -FilePath (Join-Path $Results 'q8-kernel.log')

$prompt = 'Once upon a time,'
for ($run = 1; $run -le 5; $run++) {
    Run-Native adb @('shell', "$remote/edge-cli $remote/model.gguf 4 1024 32 '$prompt' 2>&1") |
        Tee-Object -FilePath (Join-Path $Results "run-$run.log")
}

if ($Profile) {
    Run-Native adb @('shell', 'command -v simpleperf') | Out-Null
    foreach ($phase in 'prefill-heavy', 'decode-heavy') {
        $profilePrompt = $prompt
        $tokens = 64
        if ($phase -eq 'prefill-heavy') {
            $profilePrompt = ('A short story begins. ' * 60) + $prompt
            $tokens = 1
        }
        $record = "simpleperf record -e cpu-clock -g -o $remote/$phase.data"
        $infer = "$remote/edge-cli $remote/model.gguf 4 1024 $tokens '$profilePrompt'"
        Run-Native adb @('shell', "$record -- $infer 2>&1") |
            Tee-Object -FilePath (Join-Path $Results "$phase-record.log")
        Run-Native adb @('shell', "simpleperf report -i $remote/$phase.data 2>&1") |
            Set-Content -Encoding utf8 (Join-Path $Results "$phase-report.txt")
        Run-Native adb @('pull', "$remote/$phase.data", (Join-Path $Results "$phase.data"))
    }
}
