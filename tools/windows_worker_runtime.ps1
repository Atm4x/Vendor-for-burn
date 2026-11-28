function Get-NativeWorkerRuntimeArguments([string[]]$Backend) {
    $gpu = @($Backend | Where-Object { $_ -in 'cuda', 'wgpu', 'trt' })
    if (!$gpu.Count) { return }
    [ordered]@{
        backends = $gpu
        backend_path = '--backend-path'
        runtime_dll = '--runtime-dll'
    }
}
