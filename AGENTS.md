# Tarnik Community development policy

This repository is PUBLIC. Only public, reviewed code and data may enter it. Never fetch or merge private commercial branches here. Push only explicit reviewed refs to `origin` (tarnik-ai/Tarnik); upstream and legacy are fetch-only. Never use push --all, --mirror or force-push. Do not publish credentials, local logs, private benchmark data or model weights. Review staged changes and run relevant tests before publishing. Preserve original copyright, licenses, third-party notices and prominent modification notices in modified inherited files. Keep existing runtime compatibility until a tested migration is approved. Do not claim untested model support or performance. Keep only one previous deployment where applicable.

## Branches and workstation access

- Work directly on `main` in the existing checkout. Do not create a local or remote branch or an additional worktree unless the user explicitly requests it. A task, bug fix, or request to publish does not imply permission to create a branch.
- Check the current branch and working tree before making changes. Preserve existing work. If branch cleanup is requested, verify ancestry against `main` before deleting merged branches. Never force-delete unmerged work.
- Use the CLI directly in the project directory for Git, file edits, builds, and checks. Do not take desktop focus, change the clipboard, or send instructions to an interactive agent unless the user explicitly requests that interaction.
