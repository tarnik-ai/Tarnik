# Tarnik Community 0.5.0 release candidate

The proposed tag is `v0.5.0-rc.1`. Check [Tarnik Releases](https://github.com/tarnik-ai/Tarnik/releases) for publication. A candidate is eligible for trials only after the corresponding archive and checksums are available. Until then, use the [source build guide](../../../install.md). The commands below that reference a tag require a published release.

## Candidate evidence

The frozen source is `868934fac2aa5d3b82f55d4181b978b12d5805a3`. Later changes on the 0.5.x line have a separate version. Run the checks below from the frozen source to reproduce this candidate.

| Check | Result |
| --- | --- |
| Linux CPU suite, CPython 3.12, tokenizers 1.0, NumPy and Pillow installed | 460 passed, including offline installer tests |
| Budget tests from a source export | 33 passed, Git history comparison skipped |
| Linux CUDA 12.8 and 13.5, GCC 13 | Both binaries compiled. IQ includes sm_80/86/89/90/120. The Blackwell build targets sm_120a. Version checks passed. |
| Local Linux archives | Verified contents, SHA-256, replacement and previous binary pair in an isolated directory |
| Windows and macOS native builds, real-device inference and performance | NOT TESTED |
| Published tag, hosted artifacts, download, installation and rollback | Pending publication and independent verification |

The local Linux builds used the host toolkits. The release workflow's container and hosted runners still require verification. Retain the matching source alongside each downloaded binary.

## Changes

- Installers, binary updates and reporting links use `tarnik-ai/Tarnik`. The executable names, model cache, `QWEN4_*` variables, `qwen4` command and HTTP model aliases remain compatible.
- Use `--version` on an engine before loading weights. The first worker line and the HTTP version endpoints report the same build. Source archives without Git report `source` in place of a commit.
- The lightweight tokenizer supports both the 0.x and 1.x Python APIs. IQ4_NL RAM launchers resolve the optional projector under the configured model directory.

## Install a published candidate

Keep the working install intact and use a separate directory for the trial. The scripts can download model weights and start a server. Review the selected track, storage space and license first. The user cache and CLI launcher are shared across installations.

Linux or Apple Silicon, from a new parent directory:

```bash
export QWEN4_RELEASE_TAG=v0.5.0-rc.1
git clone --depth 1 --branch "$QWEN4_RELEASE_TAG" https://github.com/tarnik-ai/Tarnik.git Tarnik-rc
cd Tarnik-rc
git rev-parse HEAD
bash deploy.sh --serve
```

Windows x86-64, in PowerShell:

```powershell
$env:QWEN4_RELEASE_TAG = "v0.5.0-rc.1"
git clone --depth 1 --branch $env:QWEN4_RELEASE_TAG https://github.com/tarnik-ai/Tarnik.git Tarnik-rc
Set-Location Tarnik-rc
$env:QWEN4_DIR = (Get-Location).Path
git rev-parse HEAD
.\deploy.ps1
```

Match the checkout to `commit` in `release-manifest.json`. The tag must equal `v` followed by the contents of `VERSION`. For manual downloads compare the selected archive's SHA-256 against the exact filename in `SHA256SUMS.txt` before extracting into an empty directory.

| Target | Archive | Executables |
| --- | --- | --- |
| Linux x86-64 | `qwen4_fast-linux-x86_64.tar.gz` | `qwen4_fast_iq`, `qwen4_fast` |
| Windows x86-64 | `qwen4_fast-windows-x86_64.zip` | `qwen4_fast_iq.exe`, `qwen4_fast.exe` and matching CUDA DLLs |
| macOS arm64 | `qwen4_fast-macos-arm64.tar.gz` | `qwen4_fast_metal` |

Check `GET /version`, `GET /api/version`, `GET /health` and the [chat example](../../../README.md#getting-started). A new binary must report `tarnik-0.5.0-rc.1-` followed by the first seven digits of the frozen commit. Retain the output and any platform errors.

## Upgrade and rollback

With the exact tag set in the environment, run `qwen4 update --check` first. Use `qwen4 update` for a compatible binary-only update. Keep the matching launchers. Without the variable the updater follows stable releases, which may not exist yet.

For rollback, stop only the trial instance you own, switch to the previous checkout and restart with its original command. For a previous published version, set `QWEN4_RELEASE_TAG` to that tag in the matching checkout and run `qwen4 update --force`. If offline, restore **all** files listed by the updater from their `.prev` copies as a set, including Windows DLLs, before restarting. Manual file restoration leaves the recorded update tag unchanged. Verify `--version` and reapply the intended tag with `--force` when online. Keep the shared model cache.

## Acceptance gates

```bash
bash tests/run_dev_regression.sh cpu
python3 tools/test_thinking_budget.py
python3 -m unittest tests.test_installer_scripts tests.test_scaffold_update
git diff --check
(cd web && npm ci && npm exec --offline -- tsc --noEmit && npm run build)
```

Run the Python suite with `tokenizers` and `jinja2` installed to exercise local tokenizer loading. PowerShell tests require `pwsh`. Record skips separately. A Linux CUDA build can check the version, CLI parser and draft vocabulary without weights:

```bash
tools/build_iq.sh
./qwen4_fast_iq --version
python3 tests/test_cli_prompt_validation.py ./qwen4_fast_iq
python3 tests/test_df_vocab_validation.py ./qwen4_fast_iq
tools/build_iq.sh --blackwell
./qwen4_fast --version
```

Before distribution, verify native platform builds, archive contents, model and runtime redistribution terms, real-device inference and [regression gates](../../../tests/REGRESSION.md). Validate a clean installation, upgrade and rollback using the published bytes. Historical speed and quality measurements apply only to the named historical builds.
