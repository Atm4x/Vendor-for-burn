param(
    [Parameter(Mandatory)][ValidatePattern('^\d+\.\d+\.\d+$')][string]$Version,
    [Parameter(Mandatory)][ValidateSet('cuda', 'cpu', 'wgpu')][string[]]$Backend,
    [Parameter(Mandatory)][string]$ExePath,
    [Parameter(Mandatory)][string]$OutputRoot,
    [string]$Name = 'rvc_v2'
)

$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $OutputRoot) { throw 'Use a new empty package destination' }
$exe = Get-Item -LiteralPath $ExePath -ErrorAction Stop
if ($exe.PSIsContainer -or ($exe.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw 'Expected a regular worker executable'
}
if ($exe.Name -ne 'rvc-worker.exe') { throw 'Expected rvc-worker.exe' }
$root = Join-Path $OutputRoot 'package'
New-Item -ItemType Directory -Path $root -Force | Out-Null
Copy-Item -LiteralPath $exe.FullName -Destination (Join-Path $root 'rvc-worker.exe')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'IPC_STDIO_WORKER.md') -Destination $root
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'distribution.json') -Destination $root
$binary = Join-Path $root 'rvc-worker.exe'
$installPlan = 'install-plan.json'
$plan = Get-Content -LiteralPath (Join-Path $PSScriptRoot $installPlan) -Raw | ConvertFrom-Json
$plan.models[0].model_id = $Name
$plan.models[0].launch_arguments = @('--name', $Name)
$plan | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $root $installPlan) -Encoding utf8NoBOM
$manifest = [ordered]@{
    schema_version = 1
    package_id = 'rvc-v2'
    package_version = $Version
    source_revision = git -C $PSScriptRoot rev-parse HEAD
    os = 'windows'
    arch = 'x86_64'
    worker_protocol = 1
    name = $Name
    version = $Version
    backends = $Backend
    executable = [ordered]@{
        path = 'rvc-worker.exe'
        size_bytes = (Get-Item -LiteralPath $binary).Length
        sha256 = (Get-FileHash -LiteralPath $binary -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    required_launch_arguments = @('--backend', '--voice', '--hubert', '--rmvpe', '--input-dir', '--output-dir')
    install_plan = $installPlan
    private_weights_included = $false
}
. (Join-Path $PSScriptRoot '../../tools/windows_worker_runtime.ps1')
if ($runtime = Get-NativeWorkerRuntimeArguments $Backend) { $manifest.native_runtime = $runtime }
if ($Backend.Count -eq 1) { $manifest.backend = $Backend[0] }
$manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $root 'worker-manifest.json') -Encoding utf8NoBOM
Write-Host 'Worker packaged with a download plan for its engine weights.'
