param(
    [Parameter(Mandatory)][string]$Repository,
    [Parameter(Mandatory)][string]$Tag,
    [Parameter(Mandatory)][string]$Staged,
    [Parameter(Mandatory)][string]$ExistingIndex
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$publication = Get-Content -LiteralPath (Join-Path $Staged 'publication.json') -Raw | ConvertFrom-Json -AsHashtable
$indexPath = Join-Path $Staged 'staged-release-index.json'
$index = Get-Content -LiteralPath $indexPath -Raw | ConvertFrom-Json
foreach ($name in $publication.upload) {
    $entry = @($index.packages | Where-Object path -CEQ $name)
    $path = Join-Path $Staged $name
    $modelAsset = if ($publication.model_assets) { $publication.model_assets[$name] }
    $expectedSize = if ($modelAsset) { $modelAsset.size } elseif ($entry.Count -eq 1) { $entry[0].size_bytes } else { throw "Unknown staged asset '$name'" }
    $expectedDigest = if ($modelAsset) { $modelAsset.digest } else { "sha256:$($entry[0].sha256)" }
    $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ((Get-Item -LiteralPath $path).Length -ne $expectedSize -or "sha256:$hash" -cne $expectedDigest) {
        throw "Staged asset '$name' does not match the index"
    }
    gh release upload $Tag $path --repo $Repository
}

$indexDigest = (Get-FileHash -LiteralPath $indexPath -Algorithm SHA256).Hash.ToLowerInvariant()
$PSNativeCommandUseErrorActionPreference = $false
for ($attempt = 1; $attempt -le 3; $attempt++) {
    gh release upload $Tag $indexPath --repo $Repository --clobber
    $digest = gh api "repos/$Repository/releases/tags/$Tag" --jq '.assets[] | select(.name == "staged-release-index.json") | .digest'
    if ($digest -ceq "sha256:$indexDigest") { break }
    if ($attempt -eq 3) {
        if (!$digest) { gh release upload $Tag $ExistingIndex --repo $Repository }
        throw 'Could not publish and verify the new Windows release index'
    }
    Start-Sleep -Seconds (2 * $attempt)
}

$PSNativeCommandUseErrorActionPreference = $true
gh release edit $Tag --repo $Repository --title 'Native workers (Windows x64)' --notes @'
Windows packages are updated independently. The signed release index records each active ZIP. Model weights are installed separately.

Fish Speech 1.5 SafeTensors are derived from the [Fish Audio release](https://huggingface.co/fishaudio/fish-speech-1.5/tree/275a984d33c33659e39eed41ff5bcd6e67517f4c), with tensor serialization and normalization adapted for this worker. The derived weights are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
'@

$PSNativeCommandUseErrorActionPreference = $false
foreach ($name in $publication.replaced) {
    gh release delete-asset $Tag $name --repo $Repository --yes
    if ($LASTEXITCODE -ne 0) { Write-Warning "Could not remove the superseded asset '$name'" }
}
