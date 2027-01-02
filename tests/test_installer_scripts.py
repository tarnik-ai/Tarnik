# Tarnik modifications: exercise the public and explicitly pinned installer paths offline.
"""Installer regression checks using only local fake commands and files."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class InstallerTests(unittest.TestCase):
    @unittest.skipUnless(os.name != "nt" and shutil.which("bash"), "Bash required")
    def test_failed_pull_is_visible_and_prevents_deploy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing = root / "existing"
            (existing / ".git").mkdir(parents=True)
            (existing / "deploy.sh").write_text("echo UNEXPECTED_DEPLOY\n")
            commands = root / "bin"
            commands.mkdir()
            git = commands / "git"
            git.write_text('#!/usr/bin/env bash\n'
                           'if [[ "$3" == remote ]]; then echo https://github.com/tarnik-ai/Tarnik.git; exit 0; fi\n'
                           'printf "simulated git pull failure\\n" >&2\nexit 37\n')
            git.chmod(0o755)
            result = subprocess.run(
                ["bash", str(ROOT / "install.sh")], cwd=ROOT, capture_output=True, text=True,
                env={"HOME": tmp, "QWEN4_DIR": str(existing), "PATH": str(commands) + os.pathsep + os.environ["PATH"]},
            )
            self.assertEqual(result.returncode, 37, result.stdout + result.stderr)
            self.assertIn("simulated git pull failure", result.stderr)
            self.assertNotIn("UNEXPECTED_DEPLOY", result.stdout)

    @unittest.skipUnless(os.name != "nt" and shutil.which("bash") and shutil.which("git"), "Bash and Git required")
    def test_installer_pins_and_rolls_back_launchers_from_local_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            env = dict(HOME=tmp, PATH=os.environ["PATH"], GIT_CONFIG_GLOBAL=os.devnull,
                       GIT_CONFIG_NOSYSTEM="1", GIT_ALLOW_PROTOCOL="file", QWEN4_REPO_URL=source.as_uri())

            def git(*args):
                subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.test", *args],
                               cwd=source, env=env, check=True, capture_output=True)

            git("init", "-q")
            for tag in ("v1", "v2"):
                (source / "deploy.sh").write_text(f'echo "launched {tag} $*"\n')
                git("add", "deploy.sh")
                git("commit", "-qm", tag)
                git("tag", tag)
            for tag in ("v1", "v2", "missing", "v1"):
                result = subprocess.run(["bash", str(ROOT / "install.sh"), "--skip-run"], cwd=source,
                                        env={**env, "QWEN4_RELEASE_TAG": tag}, text=True, capture_output=True)
                if tag == "missing":
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn("launched", result.stdout)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(f"launched {tag} --skip-run", result.stdout)
                    self.assertTrue((Path(tmp) / ".tarnik/source/deploy.sh").is_file())

    @unittest.skipUnless(os.name != "nt" and shutil.which("bash"), "Bash required")
    def test_installer_never_pulls_existing_fork(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()
            (root / "deploy.sh").write_text("echo UNEXPECTED_DEPLOY\n")
            git = root / "git"
            git.write_text('#!/usr/bin/env bash\n'
                           'echo "$@" >> "$HOME/calls"\n'
                           'echo https://github.com/other/fork.git\n')
            git.chmod(0o755)
            result = subprocess.run(
                ["bash", str(ROOT / "install.sh")], cwd=root, capture_output=True, text=True,
                env={"HOME": tmp, "QWEN4_DIR": tmp, "PATH": tmp + os.pathsep + os.environ["PATH"]},
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("QWEN4_DIR", result.stderr)
            self.assertNotIn("pull", (root / "calls").read_text())
            self.assertNotIn("UNEXPECTED_DEPLOY", result.stdout)

    @unittest.skipUnless(os.name != "nt" and shutil.which("bash"), "Bash required")
    def test_deploy_pinned_release_and_failure_preserve_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy(ROOT / "deploy.sh", root)
            (root / "tools").mkdir()
            shutil.copy(ROOT / "tools/scaffold.py", root / "tools")
            (root / "tools/download_weights.py").write_text(
                'import sys\nif "--resolve-only" in sys.argv: print(\'{"models_dir":"models","cached":true}\')\n')
            (root / ".venv/bin").mkdir(parents=True)
            for name, script in {
                ".venv/bin/python": '[[ "$1" == "-c" ]] && exit 0\nexec python3 "$@"',
                "nvidia-smi": 'echo "0, Fake GPU, 10, 16000, 8.6, 555, GPU-abc"',
                "uname": 'if [[ "$1" == "-m" ]]; then echo x86_64; else echo Linux; fi',
                "curl": '''
while (( $# )); do
    case "$1" in
        https://*) url="$1" ;;
        -o) shift; out="$1" ;;
    esac
    shift
done
echo "$url" >> "$HOME/calls"
[[ -f "$HOME/${url##*/}" ]] || exit 22
cp "$HOME/${url##*/}" "$out" && printf 200
''',
            }.items():
                (root / name).write_text("#!/usr/bin/env bash\n" + script + "\n")
                (root / name).chmod(0o755)
            tag = "v0.5.0-rc.1"
            asset = root / "qwen4_fast-linux-x86_64.tar.gz"
            sums = root / "SHA256SUMS.txt"
            target = root / "qwen4_fast_iq"
            target.write_bytes(b"old")
            target.chmod(0o755)
            state = root / ".qwen4_fast/state.json"
            env = {"HOME": tmp, "PATH": tmp + os.pathsep + os.environ["PATH"], "QWEN4_RELEASE_TAG": tag}

            def deploy():
                return subprocess.run(["bash", "deploy.sh", "--skip-run"], cwd=root, env=env,
                                      text=True, capture_output=True, timeout=20)

            # A global state file predating root tracking cannot establish a local binary's origin.
            state.parent.mkdir()
            original = json.dumps({"binary_release_tag": tag, "binary_release_repo": "tarnik-ai/Tarnik"})
            state.write_text(original)
            result = deploy()
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn(tag, result.stderr)
            self.assertEqual(target.read_bytes(), b"old")
            self.assertEqual(state.read_text(), original)
            with tarfile.open(asset, "w:gz") as archive:
                for item in ("qwen4_fast_iq", "qwen4_fast"):
                    member = tarfile.TarInfo(item)
                    member.size = 3
                    archive.addfile(member, io.BytesIO(b"new"))
            sums.write_text("0" * 64 + f"  {asset.name}\n")
            result = deploy()
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("SHA-256", result.stderr)
            self.assertEqual(target.read_bytes(), b"old")
            self.assertEqual(state.read_text(), original)
            sums.write_text(hashlib.sha256(asset.read_bytes()).hexdigest() + f"  {asset.name}\n")
            result = deploy()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(target.read_bytes(), b"new")
            self.assertEqual((root / "qwen4_fast_iq.prev").read_bytes(), b"old")
            self.assertEqual(json.loads(state.read_text())["binary_release_tag"], tag)
            for name in ("tarnik", "qwen4"):
                launcher = root / ".local/bin" / name
                help_text = subprocess.check_output([launcher, "connect", "--help"], env=env, text=True, timeout=10)
                self.assertIn("usage: tarnik connect", help_text)
            for url in (root / "calls").read_text().splitlines():
                self.assertTrue(url.startswith(f"https://github.com/tarnik-ai/Tarnik/releases/download/{tag}/"), url)
            env.pop("QWEN4_RELEASE_TAG")
            asset.unlink()
            # The installed release is safe for offline reuse in this directory only.
            self.assertEqual(deploy().returncode, 0)
            stored = json.loads(state.read_text())
            stored.update(binary_release_tag="local-source", binary_release_target="qwen4_fast")
            state.write_text(json.dumps(stored))
            self.assertNotEqual(deploy().returncode, 0)
            stored["binary_release_target"] = target.name
            state.write_text(json.dumps(stored))
            self.assertEqual(deploy().returncode, 0)
            for mask in ("", "-1", "GPU-missing"):
                env["CUDA_VISIBLE_DEVICES"] = mask
                blocked = deploy()
                self.assertNotEqual(blocked.returncode, 0)
                self.assertIn("CUDA_VISIBLE_DEVICES", blocked.stderr)
            env["CUDA_VISIBLE_DEVICES"] = "GPU-ab"
            if sys.platform.startswith("linux"):
                (root / "cargo").write_text("#!/bin/sh\nexit 1\n")
                (root / "cargo").chmod(0o755)
                (root / "tools/tarnik-linux-sm86.sh").write_text('echo "SM86 $1"\n')
                result = subprocess.run(["bash", "deploy.sh", "--skip-run", "--bench", "--harness", "opencode", "--build-from-source"],
                                        cwd=root, env=env, text=True, capture_output=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("SM86 build", result.stdout)
                self.assertIn("SM86 install", result.stdout)
                self.assertEqual(target.read_bytes(), b"new")

    @unittest.skipUnless(shutil.which("pwsh") or shutil.which("powershell"), "PowerShell required")
    def test_windows_release_launcher_sync_uses_tag_and_preserves_files(self):
        # Only the selected installer helpers run. The network and GPU are never used.
        shell = shutil.which("pwsh") or shutil.which("powershell")
        script = r'''
$ErrorActionPreference = 'Stop'
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($env:QWEN4_TEST_SCRIPT, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw ($errors | Out-String) }
foreach ($name in @('Select-VisibleGpu', 'Publish-LauncherFile', 'Sync-ReleaseLaunchers', 'Resolve-LatestRelease', 'Install-ReleaseFiles',
                    'Backup-AndSwapFile', 'Verify-ReleaseSha256', 'Write-StateBinaryTag', 'Read-StateBinaryTag')) {
    $fn = $ast.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name }, $true)
    if (-not $fn) { throw "Missing function $name" }
    . ([scriptblock]::Create($fn.Extent.Text))
}
$rows = @('0, Small, 12000, 8.6, GPU-ab12', '1, Large, 32000, 12.0, GPU-ab34')
if ((Select-VisibleGpu $rows $null).Index -ne '1') { throw 'Expected largest GPU' }
foreach ($mask in @('0', '0,1', 'GPU-ab12', 'GPU-ab1')) {
    if ((Select-VisibleGpu $rows $mask).Index -ne '0') { throw "Ignored GPU mask $mask" }
}
foreach ($mask in @('', '-1', '3', 'GPU-ab', 'GPU-ff', 'none')) {
    $refused = $false
    try { Select-VisibleGpu $rows $mask } catch { $refused = $true }
    if (-not $refused) { throw "Accepted unavailable or ambiguous GPU mask $mask" }
}
$RepoOwner = 'owner'
$RepoName = 'repo'
$InstallDir = $env:QWEN4_TEST_ROOT
$tag = 'v0.5.0-rc.1'
$script:apiResponse = @{
    tag_name = $tag
    prerelease = $true
    assets = @(
        @{ name = 'other-windows-arm64.zip'; browser_download_url = 'wrong' }
        @{ name = 'qwen4_fast-windows-x86_64.zip'; browser_download_url = 'archive' }
        @{ name = 'SHA256SUMS.txt'; browser_download_url = 'sums' }
    )
}
function Invoke-RestMethod($Uri, $Headers, $TimeoutSec) {
    $script:api = $Uri
    return $script:apiResponse
}
$release = Resolve-LatestRelease $RepoOwner $RepoName $tag
if ($release.AssetUrl -ne 'archive' -or $script:api -ne "https://api.github.com/repos/owner/repo/releases/tags/$tag") { throw 'Wrong pinned asset' }
foreach ($pin in @('', 'v0.5.0-rc.2')) {
    $refused = $false
    try { Resolve-LatestRelease $RepoOwner $RepoName $pin } catch { $refused = $true }
    if (-not $refused) { throw 'Unexpected prerelease accepted' }
}
$bin = Join-Path $InstallDir 'qwen4_fast_iq.exe'
$next = "$bin.new"
[IO.File]::WriteAllText($bin, 'old')
[IO.File]::WriteAllText($next, 'new')
$script:digest = '0' * 64
function Invoke-WebRequest($Uri, $Headers, $TimeoutSec, [switch]$UseBasicParsing) {
    return @{ Content = "$script:digest  qwen4_fast-windows-x86_64.zip" }
}
$refused = $false
try { Verify-ReleaseSha256 $release $release.AssetName $next } catch { $refused = $true }
if (-not $refused -or [IO.File]::ReadAllText($bin) -ne 'old') { throw 'Failed checksum overwrote binary' }
[IO.File]::WriteAllText($next, 'new')
$script:digest = (Get-FileHash $next).Hash
Verify-ReleaseSha256 $release $release.AssetName $next
Backup-AndSwapFile $next $bin
if ([IO.File]::ReadAllText($bin) -ne 'new' -or [IO.File]::ReadAllText("$bin.prev") -ne 'old') { throw 'Missing previous binary' }
$stage = Join-Path $InstallDir 'stage'
New-Item -ItemType Directory -Path $stage | Out-Null
$StateFile = Join-Path $InstallDir 'state.json'
[IO.File]::WriteAllText($StateFile, '{"binary_release_repo":"owner/repo","binary_release_tag":"v1"}')
if (Read-StateBinaryTag $StateFile) { throw 'Unbound state trusted' }
foreach ($name in @('qwen4_fast_iq.exe','qwen4_fast.exe','cudart64_12.dll','cublas64_12.dll','cublasLt64_12.dll')) {
    [IO.File]::WriteAllText((Join-Path $stage $name), 'release')
}
[IO.File]::WriteAllText((Join-Path $stage 'VERSION'), '0.5.0-rc.1')
$current = Join-Path $InstallDir 'tarnik_iq.exe'
[IO.File]::WriteAllText($current, 'newer')
Install-ReleaseFiles $stage $tag
if ([IO.File]::ReadAllText($current) -ne 'release' -or [IO.File]::ReadAllText($bin) -ne 'release') { throw 'Pinned launchers disagree' }
if ((Read-StateBinaryTag $StateFile) -ne $tag -or [IO.File]::ReadAllText("$bin.prev") -ne 'new') { throw 'Wrong release state' }
$stage = Join-Path $InstallDir 'failed-upgrade'
New-Item -ItemType Directory -Path $stage | Out-Null
foreach ($name in @('qwen4_fast_iq.exe','qwen4_fast.exe','cudart64_12.dll','cublas64_12.dll','cublasLt64_12.dll')) {
    [IO.File]::WriteAllText((Join-Path $stage $name), 'broken')
}
function Write-StateBinaryTag { throw 'simulated state failure' }
try { Install-ReleaseFiles $stage 'v2'; throw 'Expected swap failure' }
catch { if ($_.Exception.Message -ne 'simulated state failure') { throw } }
if ((Read-StateBinaryTag $StateFile) -ne $tag -or [IO.File]::ReadAllText($bin) -ne 'release') { throw 'Upgrade did not roll back' }
if ([IO.File]::ReadAllText("$bin.prev") -ne 'new') { throw 'Rollback lost previous backup' }
if ([IO.File]::ReadAllText($current) -ne 'release' -or [IO.File]::ReadAllText("$current.prev") -ne 'newer') { throw 'IQ rollback failed' }
New-Item -ItemType Directory -Path (Join-Path $InstallDir 'tools') | Out-Null
New-Item -ItemType Directory -Path (Join-Path $InstallDir 'profiles') | Out-Null
$dest = Join-Path $InstallDir 'tools/scaffold.py'
[IO.File]::WriteAllText($dest, 'custom scaffold')
$script:failDownload = $true
$script:downloads = @()
function Invoke-WebRequest([string]$Uri, [string]$OutFile, [switch]$UseBasicParsing) {
    $script:downloads += $Uri
    if ($script:failDownload -and $Uri.EndsWith('chat_ui.html')) { throw 'simulated failure' }
    [IO.File]::WriteAllText($OutFile, "downloaded $Uri")
}
try { Sync-ReleaseLaunchers -Tag 'v1'; throw 'Expected download failure' }
catch { if ($_.Exception.Message -ne 'simulated failure') { throw } }
if ([IO.File]::ReadAllText($dest) -ne 'custom scaffold') { throw 'Existing file was overwritten on failed sync' }
$script:failDownload = $false
$script:downloads = @()
Sync-ReleaseLaunchers -Tag 'v1'
if ($script:downloads.Count -ne 5 -or @($script:downloads | Where-Object { $_ -notlike 'https://raw.githubusercontent.com/owner/repo/v1/*' }).Count) { throw 'Wrong release tag' }
$backup = @(Get-ChildItem -LiteralPath (Join-Path $InstallDir 'tools') -Filter 'scaffold.py.bak.*')
if ($backup.Count -ne 1 -or [IO.File]::ReadAllText($backup[0].FullName) -ne 'custom scaffold') { throw 'Original script missing' }
$desktop = Join-Path $InstallDir 'Start Tarnik.cmd'
$staged = Join-Path $InstallDir 'desktop.tmp'
[IO.File]::WriteAllText($desktop, 'custom desktop launcher')
[IO.File]::WriteAllText($staged, 'new desktop launcher')
Publish-LauncherFile -SrcFile $staged -DestFile $desktop
$backup = @(Get-ChildItem -LiteralPath $InstallDir -Filter 'Start Tarnik.cmd.bak.*')
if ($backup.Count -ne 1 -or [IO.File]::ReadAllText($backup[0].FullName) -ne 'custom desktop launcher') { throw 'Original desktop launcher missing' }
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_script = root / "test.ps1"
            test_script.write_text(script, encoding="utf-8")
            result = subprocess.run(
                [shell, "-NoProfile", "-NonInteractive", "-File", str(test_script)], cwd=ROOT,
                capture_output=True, text=True,
                env={**os.environ, "QWEN4_TEST_SCRIPT": str(ROOT / "deploy.ps1"), "QWEN4_TEST_ROOT": str(root)},
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
