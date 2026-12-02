param(
    [Parameter(Mandatory)][ValidatePattern('^\d+\.\d+\.\d+$')][string]$Version,
    [Parameter(Mandatory)][string]$OutputRoot,
    [Parameter(Mandatory)][ValidateSet('fish-speech-1.5', 'f5-tts')][string]$Family
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot "windows_worker_runtime.ps1")
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path $PSScriptRoot -Parent
$definition = switch ($Family) {
    'fish-speech-1.5' {
        @{
            project = 'models/fish-speech'
            binary = 'fish-speech-worker'
            trt_required = @('--trt-dll', '--trt-cache-dir')
            trt_optional = @('--cuda-runtime-dll', '--gpu-index', '--gpu-id')
            install_plan = 'install-plan.json'
            prepare_model_assets = 'tools/prepare_download_plan.py'
        }
    }
    'f5-tts' {
        @{
            project = 'models/f5_tts'
            binary = 'f5-tts-worker'
            trt_required = @('--trt-dll', '--cuda-runtime-dll')
            trt_optional = @('--gpu-id')
            install_plan = 'install-plan.json'
        }
    }
}
if (Test-Path -LiteralPath $OutputRoot) { throw 'Use a new staging directory for this package' }
$assets = Join-Path $OutputRoot 'assets'
$package = Join-Path $OutputRoot 'package'
New-Item -ItemType Directory -Path $assets, $package | Out-Null
$llvm = Join-Path $env:ProgramFiles 'LLVM/bin'
if (Test-Path $llvm) { $env:LIBCLANG_PATH = $llvm }
$env:BINDGEN_EXTRA_CLANG_ARGS = '-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH'
$env:CUDARC_CUDA_VERSION = '12090'
rustup toolchain install 1.100.0 --profile minimal --no-self-update
$project = Join-Path $root $definition.project
$models = $definition.models
if ($definition.install_plan) {
    $planPath = Join-Path $package $definition.install_plan
    if ($definition.prepare_model_assets) {
        python (Join-Path $project $definition.prepare_model_assets) --scratch (Join-Path $OutputRoot 'model-export') --assets $assets --package $package
    } else {
        Copy-Item -LiteralPath (Join-Path $project $definition.install_plan) -Destination $package
    }
    $plan = Get-Content -Raw -LiteralPath $planPath | ConvertFrom-Json
    if ($plan.schema_version -ne 1 -or !$plan.models) { throw 'Invalid TTS download plan' }
    $models = @(foreach ($model in $plan.models) {
        if ($model.service -cne 'tts' -or !$model.model_id -or !$model.downloads) {
            throw "Invalid download plan for $($model.model_id)"
        }
        @{
            model_id = $model.model_id
            service = $model.service
            launch_arguments = @($model.launch_arguments)
            artifact_arguments = @($model.downloads.argument)
        }
    })
}
$manifest = Join-Path $project 'Cargo.toml'
$target = Join-Path $OutputRoot 'target'
Push-Location $OutputRoot
try {
    cargo '+1.100.0' build --release --locked --manifest-path $manifest --features worker-trt --bin $definition.binary --target-dir $target
} finally {
    Pop-Location
}
$exe = Join-Path $target "release/$($definition.binary).exe"
python (Join-Path $PSScriptRoot 'smoke_tts_worker.py') $exe $Family --trt
Copy-Item -LiteralPath $exe -Destination $package
$trtxSource = Join-Path $root 'models/fish-speech/third_party/trtx-0.9.1+rtx1.7'
Copy-Item -LiteralPath (Join-Path $trtxSource 'LICENSE') -Destination (Join-Path $package 'TRTX-LICENSE')
Copy-Item -LiteralPath (Join-Path $trtxSource 'LICENSE-APACHE-2.0') -Destination $package
if ($Family -eq 'fish-speech-1.5') {
    Copy-Item -LiteralPath (Join-Path $trtxSource 'PATCH.md') -Destination (Join-Path $package 'TRTX-PATCH.md')
}
$gpuOptional = @('--gpu-id')
if ($Family -eq 'fish-speech-1.5') { $gpuOptional += '--gpu-index' }
$backendArguments = @{
    cuda = @{ required = @(); optional = $gpuOptional }
    wgpu = @{ required = @(); optional = $gpuOptional }
    trt = @{ required = $definition.trt_required; optional = $definition.trt_optional }
}
$workerManifest = [ordered]@{
    schema_version = 1
    package_id = $Family
    package_version = $Version
    source_revision = git -C $root rev-parse HEAD
    os = 'windows'
    arch = 'x86_64'
    worker_protocol = 1
    tts_contract_version = 1
    backends = @('cuda', 'wgpu', 'trt')
    backend_arguments = $backendArguments
    native_runtime = Get-NativeWorkerRuntimeArguments @('cuda', 'wgpu', 'trt')
    executable = @{
        path = "$($definition.binary).exe"
        size_bytes = (Get-Item -LiteralPath $exe).Length
        sha256 = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    models = $models
}
if ($definition.install_plan) { $workerManifest.install_plan = $definition.install_plan }
$workerManifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $package 'worker-package.json') -Encoding utf8NoBOM
Compress-Archive -Path (Join-Path $package '*') -DestinationPath (Join-Path $assets "${Family}_v${Version}_win_x86_64.zip") -CompressionLevel Optimal
