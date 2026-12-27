# Tarnik Community 0.5.0 release candidate

The proposed tag is `v0.5.0-rc.2`. Check [Tarnik Releases](https://github.com/tarnik-ai/Tarnik/releases) for publication. A candidate is eligible for trials only after the corresponding archive and checksums are available. Until then, use the [source build guide](../../../install.md). The commands below that reference a tag require a published release.

## Candidate evidence

The proposed source is [`f75adc0e7a988347a72f8913ba939868c396d8f5`](https://github.com/tarnik-ai/Tarnik/commit/f75adc0e7a988347a72f8913ba939868c396d8f5). It supersedes the `rc.1` trial build at `868934fac2aa5d3b82f55d4181b978b12d5805a3`. A launcher from the earlier build could update the wrong checkout even with `QWEN4_DIR` set. The two candidates have the same engine sources. Run the checks from the proposed commit.

This checklist applies to `0.5.0-rc.2`. The [`0.5.1-rc.1` source preview](../../../CHANGELOG.md) on `main` adds `qwen4 serve` and optional Rust components. To inspect the trial source before a release, run the following from a full clone in a directory with space for a second checkout. This leaves the current installation untouched.

```sh
git worktree add --detach ../Tarnik-rc-source f75adc0e7a988347a72f8913ba939868c396d8f5
cd ../Tarnik-rc-source
cat VERSION
```

| Check | Result |
| --- | --- |
| Linux CPU suite, CPython 3.12, NumPy and Pillow | 466 passed with each of tokenizers 0.23.3 and 1.0.0 |
| Thinking budget | 33 passed per environment. One historical comparison skipped because the merge base already had the feature. The pinned Community comparison from `9b1a040` passed separately with both tokenizers. |
| Linux CUDA 12.8 and 13.5, GCC 13 | Both binaries compiled. IQ includes sm_80/86/89/90/120. The Blackwell build targets sm_120a. Version checks passed. |
| Offline release assembly | Seven expected asset names, five checksums and six manifest entries verified with stand-in archives. |
| Two isolated checkouts with local Linux archives and a simulated release API | Two runs of 27 steps each. Four conflicting target combinations per run were rejected before any request or replacement. Both versions were restored to their own directories. |
| Windows and macOS native builds, real-device inference and performance | NOT TESTED |
| Published tag, hosted artifacts, download, installation and rollback | Pending publication and independent verification |

The local Linux builds used host toolkits. The release workflow's container and hosted runners still require verification. Retain the matching source alongside each downloaded binary.

## Changes

- The updater displays the actual install path. It refuses an explicit `QWEN4_DIR` pointing to a different checkout. The launcher handles Windows console output, PowerShell UTF-8 choices and process liveness checks.
- Installers, binary updates and reporting links use `tarnik-ai/Tarnik`. The executable names, model cache, `QWEN4_*` variables, `qwen4` command and HTTP model aliases remain compatible.
- Use `--version` on an engine before loading weights. The first worker line and the HTTP version endpoints report the same build. Source archives without Git report `source` in place of a commit.
- The lightweight tokenizer supports both the 0.x and 1.x Python APIs. IQ4_NL RAM launchers resolve the optional projector under the configured model directory.

## Install a published candidate

Keep the working install intact. Use a separate directory and preferably a separate user for the trial. The scripts can download model weights and start a server. Review the selected track, storage space and license first. Installations under the same user share the cache, daemon state and CLI launcher.

Use the tagged checkout below for a trial. The website's one-line commands fetch installers from `main`, which can differ from the candidate. Start in a fresh shell without repository or API overrides. Verify the checkout SHA against the frozen source **before** launching the installer.

Linux or Apple Silicon, from a new parent directory:

```bash
export QWEN4_RELEASE_TAG=v0.5.0-rc.2
git clone --depth 1 --branch "$QWEN4_RELEASE_TAG" https://github.com/tarnik-ai/Tarnik.git Tarnik-rc
cd Tarnik-rc
test "$(git rev-parse HEAD)" = f75adc0e7a988347a72f8913ba939868c396d8f5 && bash deploy.sh --serve
```

Windows x86-64, in PowerShell:

```powershell
$env:QWEN4_RELEASE_TAG = "v0.5.0-rc.2"
git clone --depth 1 --branch $env:QWEN4_RELEASE_TAG https://github.com/tarnik-ai/Tarnik.git Tarnik-rc
Set-Location Tarnik-rc
$env:QWEN4_DIR = (Get-Location).Path
if ((git rev-parse HEAD) -ne 'f75adc0e7a988347a72f8913ba939868c396d8f5') { throw 'Unexpected checkout' }
.\deploy.ps1
```

Match the checkout to `commit` in `release-manifest.json`. The tag must equal `v` followed by the contents of `VERSION`. For manual downloads compare the selected archive's SHA-256 against the exact filename in `SHA256SUMS.txt` before extracting into an empty directory.

| Target | Archive | Executables |
| --- | --- | --- |
| Linux x86-64 | `qwen4_fast-linux-x86_64.tar.gz` | `qwen4_fast_iq`, `qwen4_fast` |
| Windows x86-64 | `qwen4_fast-windows-x86_64.zip` | `qwen4_fast_iq.exe`, `qwen4_fast.exe` and matching CUDA DLLs |
| macOS arm64 | `qwen4_fast-macos-arm64.tar.gz` | `qwen4_fast_metal` |

Check `GET /version`, `GET /api/version`, `GET /health` and the [chat example](../../../README.md#getting-started). A new binary must report `tarnik-0.5.0-rc.2-` followed by the first seven digits of the frozen commit. Retain the output and any platform errors.

## Upgrade and rollback

The `qwen4` command stores the absolute paths of the interpreter and launcher. Changing directories or setting `QWEN4_DIR` leaves those paths unchanged. Run the following from the **target checkout** with its original Python environment active. Use `python` on Windows. Set `QWEN4_DIR` to this directory if you previously set it for another checkout. Set `QWEN4_RELEASE_TAG` to the matching published tag. Without a pin the updater follows stable releases, which may not exist yet.

```sh
python3 tools/scaffold.py update --check
```

For a compatible binary-only update, confirm the reported target and run `python3 tools/scaffold.py update`. The updater replaces native runtime files only. It leaves Python scripts, Rust binaries and the checkout's `VERSION` unchanged. To switch from `main` to the trial, start in the matching source checkout and use that checkout's launcher before updating any binaries.

For rollback, stop only the trial instance you own. Return to the previous checkout and reuse its original binaries. To reinstall a previous published version, pin its tag in that checkout, repeat the check above and run `python3 tools/scaffold.py update --force`. Reinstalling the trial tag restores the same version. A fresh first install may have no previous files or published release.

If offline, restore **all** files listed by the updater from their matching `.prev` copies as a set, including Windows DLLs. Manual restoration leaves the recorded update tag unchanged. Verify the target engine with `--version` and reapply the intended tag with `--force` when online. If the trial replaced your CLI launcher, run `python3 tools/scaffold.py --install-shim` from the restored checkout using its interpreter. Restart with the original command. Keep the shared model cache.

## Acceptance gates

```bash
bash tests/run_dev_regression.sh cpu
python3 tools/test_thinking_budget.py
python3 -m unittest tests.test_installer_scripts tests.test_scaffold_update
git diff --check
(cd web && npm ci && npm exec --offline -- tsc --noEmit && npm run build)
```

Run the Python suite with `tokenizers` and `jinja2` installed to exercise local tokenizer loading. PowerShell tests require `pwsh`. Record skips separately. A Linux CUDA build can report its version before loading a device. Run the remaining CLI checks on a provisioned test machine because valid inputs can proceed to device initialization.

```bash
tools/build_iq.sh
./qwen4_fast_iq --version
python3 tests/test_cli_prompt_validation.py ./qwen4_fast_iq
python3 tests/test_df_vocab_validation.py ./qwen4_fast_iq
tools/build_iq.sh --blackwell
./qwen4_fast --version
```

Before distribution, verify native platform builds, archive contents, model and runtime redistribution terms, real-device inference and [regression gates](../../../tests/REGRESSION.md). Validate a clean installation, upgrade and rollback using the published bytes. Historical speed and quality measurements apply only to the named historical builds.
