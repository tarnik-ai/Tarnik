#Requires -Version 5.1
<#
.SYNOPSIS
  One-line Windows setup & launcher for Tarnik (RTX 3060 / 3080 Ti / 3090 / 40xx / 50xx / A100 / H100).
  Tarnik is the independent public project derived from qwen4_fast (see README).
  Tarnik modifications: pin Windows releases, verify the exact asset and preserve runtime backups.
  Run in PowerShell:
    irm https://raw.githubusercontent.com/tarnik-ai/Tarnik/main/deploy.ps1 | iex

.DESCRIPTION
  Fast, resumable, zero-double-download Windows onboarding:
    1. Detects the first visible NVIDIA GPU, or highest VRAM if unrestricted.
    2. Downloads SHA-256-verified prebuilt Windows engine + CUDA runtime DLLs (zero Visual Studio
       / CUDA Toolkit) with tag-tracked automatic upgrades & .prev backup before swap.
    3. Syncs launcher scripts to the installed release tag (serve.py, scaffold.py, download_weights.py, chat_ui.html).
    4. Collects your client/harness, project folder, and phone QR choices (~8s)
       and installs missing CLI tools before the big weight download.
    5. Downloads weights into a shared cache (~/.tarnik/models or existing ~/.qwen4_fast/models) with true GiB / MB/s / ETA
       and automatic resume (never downloads twice even if re-run or re-cloned).
#>

& {
param(
    [string[]]$CliArgs = @()
)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor [Net.SecurityProtocolType]::Tls13 } catch { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 }
Push-Location
try {

function Assert-Ok([string]$Step) {
    if ($LASTEXITCODE -ne 0) {
        throw "$Step failed with exit code $LASTEXITCODE."
    }
}

function Read-StateBinaryTag([string]$StatePath) {
    if (-not (Test-Path $StatePath)) { return "" }
    try {
        $raw = Get-Content -Path $StatePath -Raw -Encoding UTF8
        if (-not $raw -or -not $raw.Trim()) { return "" }
        $obj = $raw | ConvertFrom-Json
        if ($obj.binary_release_repo -ne "$RepoOwner/$RepoName") { return "" }
        if ($obj.binary_release_root -ne $InstallDir) { return "" }
        if ($obj.binary_release_tag -eq 'local-source' -and $obj.binary_release_target -ne $BinName) { return "" }
        if ($obj -and $obj.PSObject.Properties["binary_release_tag"] -and $obj.binary_release_tag) {
            return ([string]$obj.binary_release_tag).Trim()
        }
    } catch { throw "Cannot read $StatePath. Refusing to replace it." }
    return ""
}

function Write-StateBinaryTag([string]$StatePath, [string]$Tag) {
    $dir = Split-Path -Parent $StatePath
    if ($dir) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    $obj = $null
    if (Test-Path $StatePath) {
        try {
            $raw = Get-Content -Path $StatePath -Raw -Encoding UTF8
            if ($raw -and $raw.Trim()) { $obj = $raw | ConvertFrom-Json }
        } catch { throw "Cannot read $StatePath. Refusing to replace it." }
    }
    if ($null -eq $obj) { $obj = [PSCustomObject]@{} }
    if ($obj -isnot [PSCustomObject]) { throw "Expected a JSON object in $StatePath. Refusing to replace it." }
    $obj | Add-Member -NotePropertyName "binary_release_repo" -NotePropertyValue "$RepoOwner/$RepoName" -Force
    $obj | Add-Member -NotePropertyName "binary_release_root" -NotePropertyValue $InstallDir -Force
    $target = if ($Tag -eq "local-source") { $BinName } else { "" }
    $obj | Add-Member -NotePropertyName "binary_release_target" -NotePropertyValue $target -Force
    $obj | Add-Member -NotePropertyName "binary_release_tag" -NotePropertyValue $Tag -Force
    $json = ($obj | ConvertTo-Json -Depth 10) + "`n"
    $tmp = "$StatePath.tmp"
    [System.IO.File]::WriteAllText($tmp, $json, (New-Object System.Text.UTF8Encoding($false)))
    Move-Item -Path $tmp -Destination $StatePath -Force
}

function Resolve-LatestRelease([string]$Owner, [string]$Name, [string]$PinnedTag) {
    $defaultAsset = "qwen4_fast-windows-x86_64.zip"
    $apiUrl = if ($PinnedTag) {
        "https://api.github.com/repos/$Owner/$Name/releases/tags/$([Uri]::EscapeDataString($PinnedTag))"
    } else {
        "https://api.github.com/repos/$Owner/$Name/releases/latest"
    }
    try {
        $rel = Invoke-RestMethod -Uri $apiUrl -Headers @{"User-Agent"="tarnik"; "Accept"="application/vnd.github+json"} -TimeoutSec 10
    } catch {
        if ($PinnedTag -and $_.Exception.Response.StatusCode -eq 404) { throw "Release $PinnedTag not found." }
        $rel = $null
    }
    if ($rel) {
        if (-not $rel.tag_name -or $rel.draft -or ($rel.prerelease -and -not $PinnedTag) -or
            ($PinnedTag -and $rel.tag_name -cne $PinnedTag)) {
            throw "No matching published release at $apiUrl. Set QWEN4_RELEASE_TAG for a prerelease."
        }
        $asset = $rel.assets | Where-Object { $_.name -ceq $defaultAsset } | Select-Object -First 1
        $sums = $rel.assets | Where-Object { $_.name -ceq "SHA256SUMS.txt" } | Select-Object -First 1
        if (-not $asset.browser_download_url -or -not $sums.browser_download_url) {
            throw "Release $($rel.tag_name) must include $defaultAsset and SHA256SUMS.txt."
        }
        return @{
            Tag       = [string]$rel.tag_name
            AssetName = $defaultAsset
            AssetUrl  = [string]$asset.browser_download_url
            AssetSize = [int64]$asset.size
            SumsUrl   = [string]$sums.browser_download_url
        }
    }

    # Fallback: resolve redirect without GitHub API rate limits
    $tag = $PinnedTag
    if (-not $tag) {
        try {
            $req = [System.Net.HttpWebRequest]::Create("https://github.com/$Owner/$Name/releases/latest")
            $req.Method = "HEAD"
            $req.AllowAutoRedirect = $true
            $req.Timeout = 10000
            $req.UserAgent = "tarnik"
            $resp = $req.GetResponse()
            $finalUri = $resp.ResponseUri.AbsoluteUri
            $resp.Close()
            if ($finalUri -match "/releases/tag/([^/?#]+)") {
                $tag = $Matches[1]
            }
        } catch {}
    }
    if (-not $tag) { return $null }

    $tagRef = [Uri]::EscapeDataString($tag)
    return @{
        Tag          = $tag
        AssetName    = $defaultAsset
        AssetUrl     = "https://github.com/$Owner/$Name/releases/download/$tagRef/$defaultAsset"
        AssetSize    = 0
        SumsUrl      = "https://github.com/$Owner/$Name/releases/download/$tagRef/SHA256SUMS.txt"
    }
}

function Verify-ReleaseSha256($ReleaseInfo, [string]$AssetName, [string]$LocalFile) {
    $tagLabel = if ($ReleaseInfo.Tag) { $ReleaseInfo.Tag } else { "latest" }
    if (-not $ReleaseInfo.SumsUrl) {
        throw "Missing SHA256SUMS.txt for $tagLabel."
    }
    $sumsUrl = $ReleaseInfo.SumsUrl
    $sumsText = $null
    $savedProg = $ProgressPreference
    $ProgressPreference = 'SilentlyContinue'
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri $sumsUrl -Headers @{"User-Agent"="tarnik"} -TimeoutSec 20
        if ($resp.Content -is [byte[]]) {
            $sumsText = [System.Text.Encoding]::UTF8.GetString($resp.Content)
        } else {
            $sumsText = [string]$resp.Content
        }
    } catch {
        throw "SHA-256 verification failed: could not download SHA256SUMS.txt from $sumsUrl ($($_.Exception.Message))."
    } finally {
        $ProgressPreference = $savedProg
    }

    $expected = ""
    foreach ($rawLine in ($sumsText -split "`r?`n")) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith("#")) { continue }
        if ($line -match "^([0-9a-fA-F]{64})\s+\*?(.+)$") {
            $digest = $Matches[1].ToLowerInvariant()
            $fname = $Matches[2].Trim()
            if ($fname -eq $AssetName -or ([System.IO.Path]::GetFileName($fname) -eq $AssetName)) {
                $expected = $digest
                break
            }
        }
    }
    if (-not $expected) {
        throw "SHA-256 verification failed: SHA256SUMS.txt on release $tagLabel has no entry for $AssetName."
    }

    $actual = (Get-FileHash -Path $LocalFile -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        Remove-Item -Path $LocalFile -Force -ErrorAction SilentlyContinue
        throw "SHA-256 checksum mismatch for $AssetName! Expected: $expected, Actual: $actual. Refusing unverified binary."
    }
    Write-Host "  SHA-256 verified ($($actual.Substring(0, 12))...)" -ForegroundColor Green
}

function Backup-AndSwapFile([string]$SrcFile, [string]$DestFile) {
    if (Test-Path -LiteralPath $DestFile) {
        $item = Get-Item -LiteralPath $DestFile -Force
        if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Refusing to replace unsafe runtime path $DestFile."
        }
        [IO.File]::Replace($SrcFile, $DestFile, "$DestFile.prev")
    } else {
        [IO.File]::Move($SrcFile, $DestFile)
    }
}

function Install-ReleaseFiles([string]$StageDir, [string]$Tag) {
    $iq = if (Test-Path -LiteralPath (Join-Path $StageDir "tarnik_iq.exe")) { "tarnik_iq.exe" } else { "qwen4_fast_iq.exe" }
    $files = @($iq, "qwen4_fast.exe", "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")
    # Pinned launchers use the historical filename. Keep both entry points in sync on downgrade.
    if ($iq -eq "qwen4_fast_iq.exe" -and (Test-Path -LiteralPath (Join-Path $InstallDir "tarnik_iq.exe"))) {
        [IO.File]::Copy((Join-Path $StageDir $iq), (Join-Path $StageDir "tarnik_iq.exe"))
        $files += "tarnik_iq.exe"
    }
    $versionPath = Join-Path $StageDir "VERSION"
    if ((Test-Path -LiteralPath $versionPath) -and $Tag.StartsWith("v") -and
        ("v" + [IO.File]::ReadAllText($versionPath).Trim()) -cne $Tag) {
        throw "Archive VERSION does not match $Tag."
    }
    if (-not (Test-Path -LiteralPath (Join-Path $InstallDir ".git"))) {
        foreach ($name in @("VERSION", "LICENSE", "THIRD_PARTY_NOTICES.md")) {
            if (Test-Path -LiteralPath (Join-Path $StageDir $name)) { $files += $name }
        }
    }
    foreach ($name in $files) {
        if (-not (Test-Path -LiteralPath (Join-Path $StageDir $name) -PathType Leaf)) {
            throw "Missing $name in Windows archive for $Tag."
        }
    }
    $swapped = @{}
    try {
        foreach ($name in $files) {
            $dest = Join-Path $InstallDir $name
            $existed = Test-Path -LiteralPath $dest
            if ($existed -and (Test-Path -LiteralPath "$dest.prev")) {
                [IO.File]::Copy("$dest.prev", (Join-Path $StageDir "$name.prev"))
            }
            Backup-AndSwapFile -SrcFile (Join-Path $StageDir $name) -DestFile $dest
            $swapped[$dest] = $existed
        }
        Write-StateBinaryTag -StatePath $StateFile -Tag $Tag
    } catch {
        foreach ($dest in $swapped.Keys) {
            try {
                if ($swapped[$dest]) {
                    $staged = Join-Path $StageDir ([IO.Path]::GetFileName($dest))
                    [IO.File]::Replace("$dest.prev", $dest, $staged)
                    if (Test-Path -LiteralPath "$staged.prev") { [IO.File]::Move("$staged.prev", "$dest.prev") }
                } else { [IO.File]::Delete($dest) }
            } catch { Write-Warning "Could not restore $dest. Check $dest.prev before retrying." }
        }
        throw
    }
}

function Publish-LauncherFile([string]$SrcFile, [string]$DestFile) {
    if (Test-Path -LiteralPath $DestFile) {
        $item = Get-Item -LiteralPath $DestFile -Force
        if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Refusing to replace unsafe launcher path $DestFile."
        }
        if ((Get-FileHash -LiteralPath $SrcFile).Hash -eq (Get-FileHash -LiteralPath $DestFile).Hash) { return }
        $backup = "$DestFile.bak.$([Guid]::NewGuid().ToString('N'))"
        [IO.File]::Replace($SrcFile, $DestFile, $backup)
        Write-Host "  Previous file saved: $backup"
    } else {
        [IO.File]::Move($SrcFile, $DestFile)
    }
}

function Sync-ReleaseLaunchers([string]$Tag) {
    if (-not $Tag -or $Tag -eq 'local-source') {
        throw "Cannot establish a launcher version for the installed binary. Set QWEN4_RELEASE_TAG to a compatible release and re-run."
    }
    $tagRef = [Uri]::EscapeDataString($Tag)
    $rawBase = "https://raw.githubusercontent.com/$RepoOwner/$RepoName/$tagRef"
    $stage = Join-Path $InstallDir ".qwen4_launchers_$([Guid]::NewGuid().ToString('N'))"
    $files = @("tools/serve.py", "tools/scaffold.py", "tools/download_weights.py", "tools/chat_ui.html", "profiles/expert_profile_q4ep.bin")
    $savedProgress = $ProgressPreference
    $ProgressPreference = 'SilentlyContinue'
    try {
        Write-Host "  Syncing launcher scripts from $Tag into $InstallDir ..."
        foreach ($rel in $files) {
            $src = Join-Path $stage $rel
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $src) | Out-Null
            Invoke-WebRequest -UseBasicParsing "$rawBase/$rel" -OutFile $src
        }
        foreach ($rel in $files) {
            Publish-LauncherFile -SrcFile (Join-Path $stage $rel) -DestFile (Join-Path $InstallDir $rel)
        }
    } finally {
        $ProgressPreference = $savedProgress
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

$RepoOwner    = if ($env:QWEN4_REPO_OWNER) { $env:QWEN4_REPO_OWNER } else { "tarnik-ai" }
$RepoName     = if ($env:QWEN4_REPO_NAME)  { $env:QWEN4_REPO_NAME }  else { "Tarnik" }
$HfRepo       = if ($env:QWEN4_HF_REPO)    { $env:QWEN4_HF_REPO }    else { "chenwainuo/Qwen4-35B-A3B-qwen4_fast" }
$StateDir = Join-Path $HOME ".qwen4_fast"
if (-not (Test-Path -LiteralPath $StateDir)) { $StateDir = Join-Path $HOME ".tarnik" }
$InstallDir = if ($env:QWEN4_DIR) { $env:QWEN4_DIR }
              elseif (Test-Path -LiteralPath (Join-Path $HOME "qwen4_fast")) { Join-Path $HOME "qwen4_fast" }
              else { Join-Path $StateDir "source" }
$Port         = if ($env:QWEN4_PORT)       { $env:QWEN4_PORT }       else { "8080" }
$PinnedTag    = if ($env:QWEN4_RELEASE_TAG) { $env:QWEN4_RELEASE_TAG.Trim() } else { "" }
$ForceUpgrade = ($env:QWEN4_FORCE_BINARY_UPDATE -eq "1") -or ($CliArgs -contains "--force-upgrade") -or ($CliArgs -contains "-ForceUpgrade")

Write-Host ""
Write-Host "=== Tarnik AI Inference Engine Windows Setup ===" -ForegroundColor Green

function Select-VisibleGpu {
    param([string[]]$Rows, $Mask)
    $filtered = $null -ne $Mask -and $Mask.Trim() -cne 'all'
    if ($filtered) { $first = ($Mask -split ',')[0].Trim() }
    $best = $null
    foreach ($ln in $Rows) {
        $p = $ln.Trim() -split '\s*,\s*'
        if ($p.Count -ne 5 -or $p[0] -notmatch '^[0-9]+$' -or
            $p[2] -notmatch '^[0-9]+$' -or $p[3] -notmatch '^[0-9]+\.[0-9]+$') { continue }
        if ($filtered) {
            if ($first -cne $p[0] -and -not ($first -cmatch '^GPU-[0-9a-fA-F-]+$' -and
                    $p[4].StartsWith($first, [StringComparison]::Ordinal))) { continue }
            if ($best) { throw 'Ambiguous GPU UUID prefix in CUDA_VISIBLE_DEVICES.' }
        }
        if (-not $best -or [int]$p[2] -gt $best.VramMb) {
            $best = @{ Index = $p[0]; Name = $p[1]; VramMb = [int]$p[2]; CcRaw = $p[3] }
        }
    }
    if (-not $best) { throw 'No usable NVIDIA GPU. Check CUDA_VISIBLE_DEVICES and nvidia-smi.' }
    return $best
}

# 1. Match the first device visible to the worker.
$nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if (-not $nvidiaSmi) {
    $fallbackSmi = "C:\Windows\System32\nvidia-smi.exe"
    if (Test-Path $fallbackSmi) { $nvidiaSmi = $fallbackSmi }
}
if (-not $nvidiaSmi) {
    throw "nvidia-smi not found. Please install the latest NVIDIA GeForce driver for your GPU first."
}

$gpuLines = & $nvidiaSmi --query-gpu=index,name,memory.total,compute_cap,uuid --format=csv,noheader,nounits
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi GPU query failed.' }
$best = Select-VisibleGpu -Rows $gpuLines -Mask $env:CUDA_VISIBLE_DEVICES
$GpuName = $best.Name
$VramMb  = $best.VramMb
$CcRaw   = $best.CcRaw
$CcMajor = [int]($CcRaw -split "\.")[0]
$CcMinor = [int]($CcRaw -split "\.")[1]
$SmNum   = "$CcMajor$CcMinor"

Write-Host "  Device : $GpuName ($VramMb MiB VRAM, sm_$SmNum)" -ForegroundColor Cyan
if ($VramMb -lt 7000) {
    throw "Qwen4-35B-A3B requires at least 8 GB NVIDIA VRAM (detected $VramMb MiB on $GpuName)."
}
if ($VramMb -lt 11000) {
    Write-Host "  8 GB GPU tier detected ($VramMb MiB): hot-VRAM/cold-UVA IQ3_XXS + 32K INT8 KV (32 GB+ system RAM recommended)." -ForegroundColor Yellow
}

if ($CcRaw -eq "12.0" -and $VramMb -ge 28000) {
    $Track = "nvfp4"
    $BinName = "qwen4_fast.exe"
    $ExtraServeArgs = "--track nvfp4 --fp6"
} elseif ($VramMb -ge 22000) {
    $Track = "ud_iq4_xs"
    $BinName = "qwen4_fast_iq.exe"
    $ExtraServeArgs = "--track ud_iq4_xs"
} else {
    $Track = "iq3_xxs"
    $BinName = "qwen4_fast_iq.exe"
    $ExtraServeArgs = "--track iq3_xxs"
}
Write-Host "  Track  : $Track (auto-matched to your GPU)"

# 2. Locate the installation directory.
if (-not $env:QWEN4_DIR -and (Test-Path (Join-Path (Get-Location) ".git"))) {
    if (Test-Path (Join-Path (Get-Location) "tools\scaffold.py")) {
        $InstallDir = (Get-Location).Path
    }
}
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$InstallDir = (Resolve-Path -LiteralPath $InstallDir).Path
if (Test-Path -LiteralPath (Join-Path $InstallDir ".git")) {
    $origin = git -C $InstallDir remote get-url origin
    Assert-Ok "Checking installation origin"
    $repo = if ($env:QWEN4_REPO_URL) { $env:QWEN4_REPO_URL } else { "https://github.com/$RepoOwner/$RepoName.git" }
    if (($origin -replace '\.git$', '') -ne ($repo -replace '\.git$', '')) {
        throw "This installation uses a different origin. Select a new QWEN4_DIR or explicitly set QWEN4_REPO_URL."
    }
    if ($PinnedTag) {
        $head = git -C $InstallDir rev-parse HEAD
        $pin = git -C $InstallDir rev-parse --verify "refs/tags/$PinnedTag^{commit}"
        if ($LASTEXITCODE -ne 0 -or $head -ne $pin) {
            throw "Check out $PinnedTag before installing its binaries or select a new QWEN4_DIR."
        }
    }
}
New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir "tools") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir "profiles") | Out-Null

$prevProg = $ProgressPreference
Set-Location $InstallDir

# 3. Ensure Python 3 + lightweight tokenizer deps (no PyTorch, no transformers!)
function Find-Python {
    foreach ($cand in @("python", "python3", "py")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd) {
            try {
                $ver = & $cmd.Source -c "import sys; print(sys.version_info.major)" 2>$null
                if ($ver -eq "3") { return $cmd.Source }
            } catch {}
        }
    }
    return $null
}

$Py = Find-Python
if (-not $Py) {
    Write-Host "[1/4] Python 3 not found — installing Python 3.12 via winget..."
    $winget = Get-Command "winget" -ErrorAction SilentlyContinue
    if (-not $winget) {
        throw "Python 3 not found and winget unavailable. Install Python 3.12 from https://www.python.org/downloads/ (check 'Add python.exe to PATH') and re-run."
    }
    & winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
    $Py = Find-Python
    if (-not $Py) {
        throw "Python 3.12 installed! Please close and reopen PowerShell, then run this command one more time."
    }
}

# 4. Locate persisted binary version and setup choices file.
New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
$StateFile = Join-Path $StateDir "state.json"
$ChoicesFile = Join-Path $StateDir "pending_choices.json"
# 5. Install lightweight tokenizer deps + SHA-256-verified prebuilt Windows engine binary (with auto-upgrade)
Write-Host ""
Write-Host "[1/4] Setting up lightweight tokenizer packages & Windows engine ($BinName)..."
$TokenizerCheck = "import tokenizers, jinja2, huggingface_hub, hf_xet; t=tokenizers.Tokenizer(tokenizers.models.BPE({'x':0}, [])); t=t.compile() if hasattr(t,'compile') else t; import sys; sys.exit(0 if t.token_to_id('x') == 0 and list(t.encode('x').ids) == [0] and t.decode([0]) == 'x' else 1)"
& $Py -c $TokenizerCheck 2>$null
if ($LASTEXITCODE -ne 0) {
    & $Py -m pip install -q --prefer-binary tokenizers jinja2 huggingface_hub hf-xet
    Assert-Ok "Installing tokenizers, jinja2 & hf-xet"
    & $Py -c $TokenizerCheck
    Assert-Ok "Checking tokenizer inference"
}

if ($Track -ne "nvfp4" -and ((Test-Path -LiteralPath (Join-Path $InstallDir "tarnik_iq.exe")) -or
    -not (Test-Path -LiteralPath (Join-Path $InstallDir "qwen4_fast_iq.exe")))) { $BinName = "tarnik_iq.exe" }
$BinPath = Join-Path $InstallDir $BinName
$InstalledTag = Read-StateBinaryTag $StateFile
$ReleaseInfo = Resolve-LatestRelease -Owner $RepoOwner -Name $RepoName -PinnedTag $PinnedTag
$LatestTag = if ($ReleaseInfo) { $ReleaseInfo.Tag } else { "" }
if (-not $LatestTag -and ($ForceUpgrade -or -not $InstalledTag -or -not (Test-Path -LiteralPath $BinPath))) {
    throw "Cannot resolve a stable release. Check https://github.com/$RepoOwner/$RepoName/releases or set QWEN4_RELEASE_TAG to an available prerelease."
}

$NeedDownload = $false
$IsUpgrade = $false
if (-not (Test-Path $BinPath)) {
    $NeedDownload = $true
} elseif ($ForceUpgrade) {
    $NeedDownload = $true
    $IsUpgrade = $true
    $fromLabel = if ($InstalledTag) { $InstalledTag } else { "untracked" }
    $toLabel = if ($LatestTag) { $LatestTag } else { "latest" }
    Write-Host "  Forcing binary upgrade for $BinName ($fromLabel -> $toLabel)..."
} elseif (-not $LatestTag) {
    $tagSuffix = if ($InstalledTag) { " ($InstalledTag)" } else { "" }
    Write-Host "  Reusing existing $BinName$tagSuffix (offline / release check skipped)"
} elseif ($InstalledTag -ceq $LatestTag) {
    Write-Host "  Up to date: $BinName ($InstalledTag)" -ForegroundColor Green
} else {
    $NeedDownload = $true
    $IsUpgrade = $true
    $fromLabel = if ($InstalledTag) { $InstalledTag } else { "untracked" }
    Write-Host "  New release available for $BinName ($fromLabel -> $LatestTag)" -ForegroundColor Cyan
}

if ($NeedDownload) {
    $downloaded = $false
    $stageDir = Join-Path $InstallDir ".qwen4_stage_$([Guid]::NewGuid().ToString('N'))"
    $zipPath = "$stageDir.zip"
    $downloadOk = $false

    try {
        if ($ReleaseInfo -and $ReleaseInfo.AssetUrl) {
            $sizeNote = if ($ReleaseInfo.AssetSize -gt 0) { " ($([math]::Round($ReleaseInfo.AssetSize / 1MB, 1)) MB)" } else { "" }
            Write-Host "  Downloading $($ReleaseInfo.AssetName)$sizeNote from $($ReleaseInfo.Tag)..."
            $curlExe = Get-Command "curl.exe" -ErrorAction SilentlyContinue
            if ($curlExe) {
                & $curlExe.Source -fL --retry 2 --retry-delay 1 --progress-bar $ReleaseInfo.AssetUrl -o $zipPath
                if ($LASTEXITCODE -eq 0 -and (Test-Path $zipPath)) { $downloadOk = $true }
            } else {
                $ProgressPreference = 'SilentlyContinue'
                Invoke-WebRequest -UseBasicParsing $ReleaseInfo.AssetUrl -OutFile $zipPath
                $ProgressPreference = $prevProg
                if (Test-Path $zipPath) { $downloadOk = $true }
            }
        }
    } catch {
        $ProgressPreference = $prevProg
        Write-Host "  Prebuilt Windows release download failed ($($_.Exception.Message))." -ForegroundColor Yellow
        Remove-Item -Path $zipPath -Force -ErrorAction SilentlyContinue
    }

    if ($downloadOk) {
        try {
            # SHA-256 verification runs OUTSIDE fallback catch so mismatch ALWAYS hard-fails!
            Verify-ReleaseSha256 -ReleaseInfo $ReleaseInfo -AssetName $ReleaseInfo.AssetName -LocalFile $zipPath

            New-Item -ItemType Directory -Path $stageDir | Out-Null
            Expand-Archive -LiteralPath $zipPath -DestinationPath $stageDir
            Install-ReleaseFiles -StageDir $stageDir -Tag $ReleaseInfo.Tag
            if ($Track -ne "nvfp4") {
                $BinName = if (Test-Path -LiteralPath (Join-Path $InstallDir "tarnik_iq.exe")) { "tarnik_iq.exe" } else { "qwen4_fast_iq.exe" }
            }
            $downloaded = $true
            Write-Host "  Ready: $BinName ($($ReleaseInfo.Tag))" -ForegroundColor Green
        } finally {
            Remove-Item -Path $zipPath -Force -ErrorAction SilentlyContinue
            Remove-Item -Path $stageDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    if (-not $downloaded) {
        Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue
        if ($PinnedTag -or $ForceUpgrade) {
            throw "Could not download $($ReleaseInfo.AssetName) for $LatestTag. Existing files unchanged."
        } elseif ($IsUpgrade -and $InstalledTag -and (Test-Path $BinPath)) {
            Write-Host "  WARNING: Upgrade download unavailable; keeping existing $BinName." -ForegroundColor Yellow
        } else {
            $nvcc = Get-Command "nvcc" -ErrorAction SilentlyContinue
            if (-not $nvcc) {
                throw "Could not fetch prebuilt $BinName and nvcc was not found. Check https://github.com/$RepoOwner/$RepoName/releases or install CUDA Toolkit + VS C++ Build Tools."
            }
            if (-not (Test-Path (Join-Path $InstallDir "csrc\engine_iq.cu"))) {
                throw "Local build requires full git repo: git clone https://github.com/$RepoOwner/$RepoName.git; cd $RepoName; powershell -ExecutionPolicy Bypass -File .\deploy.ps1"
            }
            $version = (Get-Content -LiteralPath "VERSION" -Raw).Trim()
            if ($version -notmatch '^[0-9]+\.[0-9]+\.[0-9]+(-[a-zA-Z0-9.-]+)?$') { throw "Invalid VERSION" }
            $revision = "source"
            if (Test-Path -LiteralPath ".git") {
                $revision = (git rev-parse HEAD).Substring(0, 7)
                git diff --quiet HEAD -- csrc VERSION
                if ($LASTEXITCODE -ne 0) { $revision += "-dirty" }
            }
            $stamp = [IO.Path]::GetTempFileName()
            try {
                [IO.File]::WriteAllText($stamp, ('#define QWEN4_BUILD_VERSION "tarnik-' + $version + '-' + $revision + '"'))
                if ($Track -ne "nvfp4") { $BinName = "tarnik_iq.exe"; $BinPath = Join-Path $InstallDir $BinName }
                Write-Host "  Compiling $BinName locally for sm_$SmNum..."
                if ($Track -eq "nvfp4") {
                    & nvcc -include $stamp -O3 -std=c++17 -Icsrc "-gencode=arch=compute_120a,code=sm_120a" --use_fast_math csrc\engine.cu -o qwen4_fast.exe.new -lcudart -lcublasLt
                } else {
                    & nvcc -include $stamp -O3 -std=c++17 -Icsrc --use_fast_math "-gencode=arch=compute_$SmNum,code=sm_$SmNum" csrc\engine_iq.cu -lcublas -o tarnik_iq.exe.new
                }
                Assert-Ok "Compiling $BinName"
                Backup-AndSwapFile -SrcFile "$BinPath.new" -DestFile $BinPath
            } finally { Remove-Item -LiteralPath $stamp -Force -ErrorAction SilentlyContinue }
            Write-StateBinaryTag -StatePath $StateFile -Tag "local-source"
        }
    }
}

# Use the version actually installed, including when an upgrade fell back to the previous binary.
Write-Host "[2/4] Setting up launchers & collecting client choices..."
if (-not (Test-Path (Join-Path $InstallDir ".git")) -and (Read-StateBinaryTag $StateFile) -ne 'local-source') {
    Sync-ReleaseLaunchers -Tag (Read-StateBinaryTag $StateFile)
}
& $Py (Join-Path $InstallDir "tools\scaffold.py") --collect-choices $ChoicesFile
Assert-Ok "Interactive setup"

# 6. Zero-double-download resumable weights with aggregate GiB / MB/s / ETA!
Write-Host ""
Write-Host "[3/4] Checking & downloading pre-packed $Track weights..."
$resJson = & $Py (Join-Path $InstallDir "tools\download_weights.py") --track $Track --resolve-only | ConvertFrom-Json
$ModelsDir = $resJson.models_dir
& $Py (Join-Path $InstallDir "tools\download_weights.py") --repo $HfRepo --track $Track --models-dir $ModelsDir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 7. Install tarnik.cmd and the qwen4.cmd alias from the matching launcher.
& $Py (Join-Path $InstallDir "tools\scaffold.py") --install-shim
Assert-Ok "Installing CLI shim"
$Desktop = [Environment]::GetFolderPath("Desktop")
if ($Desktop -and (Test-Path $Desktop)) {
    $CmdPath = Join-Path $Desktop "Start Tarnik.cmd"
    $CmdContent = "@echo off`r`nchcp 65001 >nul`r`ncd /d `"$InstallDir`"`r`n`"$Py`" tools\scaffold.py --models-dir `"$ModelsDir`" $ExtraServeArgs --port $Port`r`npause`r`n"
    $tmpCmd = "$CmdPath.$([Guid]::NewGuid().ToString('N')).tmp"
    try {
        [System.IO.File]::WriteAllText($tmpCmd, $CmdContent, (New-Object System.Text.UTF8Encoding($false)))
        Publish-LauncherFile -SrcFile $tmpCmd -DestFile $CmdPath
        Write-Host "  Desktop launcher saved: $CmdPath" -ForegroundColor Green
    } finally {
        Remove-Item -LiteralPath $tmpCmd -Force -ErrorAction SilentlyContinue
    }
}

Write-Host ""
Write-Host "[4/4] Booting local server & launching your selected client..." -ForegroundColor Green
& $Py (Join-Path $InstallDir "tools\scaffold.py") --models-dir $ModelsDir --track $Track --port $Port --apply-choices $ChoicesFile
Assert-Ok "Launching Tarnik"
} finally {
    Pop-Location
}
} $args
