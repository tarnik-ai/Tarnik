# Tarnik modifications: check pinned release provenance and binary-only upgrades.
import contextlib
import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from tools import scaffold

FORK_RELEASES = "https://github.com/tarnik-ai/Tarnik/releases"
LATEST = "https://api.github.com/repos/tarnik-ai/Tarnik/releases/latest"
RC = "v0.5.0-rc.1"
PINNED = f"https://api.github.com/repos/tarnik-ai/Tarnik/releases/tags/{RC}"


def make_tarball(*extra, iq="qwen4_fast_iq") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, payload in (("qwen4_fast", b"new-binary\n"), (iq, b"new-iq"), *extra):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.state_file = self.root / "state.json"
        self.server_file = self.root / "server.json"
        self.asset_name = "qwen4_fast-linux-x86_64.tar.gz"
        self.archive = make_tarball()
        self.sha = hashlib.sha256(self.archive).hexdigest()
        self.archive_url = f"https://downloads.example.test/{self.asset_name}"
        self.sums_url = "https://downloads.example.test/SHA256SUMS.txt"
        self.calls = []

    def good_release(self, **kw):
        rel = {
            "tag_name": "v9.9.9",
            "published_at": "2026-01-01T00:00:00Z",
            "prerelease": False,
            "draft": False,
            "html_url": "https://github.com/tarnik-ai/Tarnik/releases/tag/v9.9.9",
            "assets": [
                {"name": self.asset_name, "size": len(self.archive),
                 "browser_download_url": self.archive_url},
                {"name": "SHA256SUMS.txt", "size": 100,
                 "browser_download_url": self.sums_url},
            ],
        }
        rel.update(kw)
        return rel

    def router(self, routes):
        def fake_urlopen(req, timeout=None):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url.startswith("https://example.test/"):
                self.assertIsNone(req.get_header("Authorization"))
            self.calls.append(url)
            if url not in routes:
                raise AssertionError(f"unexpected urlopen: {url}")
            val = routes[url]
            if isinstance(val, Exception):
                raise val
            return io.BytesIO(val)
        return fake_urlopen

    def run_update(self, routes, argv=(), env_extra=None):
        env = {k: v for k, v in os.environ.items()
               if k != "QWEN4_DIR" and not k.startswith(("QWEN4_RELEASE_", "QWEN4_REPO_"))}
        if env_extra:
            env.update(env_extra)
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, env, clear=True), \
             patch.object(scaffold, "_platform_release_asset_name", return_value=self.asset_name), \
             patch.object(scaffold, "STATE_FILE", self.state_file), \
             patch.object(scaffold, "SERVER_FILE", self.server_file), \
             patch.object(scaffold, "probe_qwen4_health", return_value=("free", {})), \
             patch.object(scaffold.urllib.request, "urlopen", side_effect=self.router(routes)):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    scaffold.cmd_update(self.repo, list(argv))
                    code = None
                except SystemExit as e:
                    code = e.code if isinstance(e.code, int) else 1
        return code, out.getvalue() + err.getvalue()

    def api_bytes(self, rel):
        return json.dumps(rel).encode()

    def test_new_worker_then_pin_legacy_package(self):
        current = self.repo / "tarnik_iq"
        for name in ("tarnik_iq", "qwen4_fast_iq"):
            self.archive = make_tarball(iq=name)
            routes = self.good_routes(LATEST, hashlib.sha256(self.archive).hexdigest())
            code, output = self.run_update(routes, argv=["--force"])
            self.assertIsNone(code, output)
            self.assertEqual(current.read_bytes(), b"new-iq")
            current.write_bytes(b"previous")
        self.assertEqual((self.repo / "tarnik_iq.prev").read_bytes(), b"previous")

    def test_invalid_update_state_is_not_replaced(self):
        self.state_file.write_text('{broken', encoding='utf-8')
        with self.assertRaises(scaffold.ConfigError):
            self.run_update({})
        self.assertEqual(self.state_file.read_text(encoding='utf-8'), '{broken')
        self.assertEqual(self.calls, [])

    def test_missing_latest_has_manual_link_and_no_fallback(self):
        with urllib.error.HTTPError(LATEST, 404, "Not Found", {}, None) as error:
            code, output = self.run_update({LATEST: error})
        self.assertEqual(code, 1)
        self.assertIn(FORK_RELEASES, output)
        self.assertEqual(self.calls, [LATEST])

    def test_pin_selects_exact_prerelease_and_ignores_previous_fork(self):
        self.state_file.write_text(json.dumps({"binary_release_tag": RC, "binary_release_repo": "old/fork"}))
        (self.repo / "VERSION").write_text("source")
        self.archive = make_tarball(("VERSION", b"0.5.0-rc.1\n"), ("LICENSE", b"license"))
        routes = self.good_routes(PINNED, hashlib.sha256(self.archive).hexdigest())
        routes[PINNED] = self.api_bytes(self.good_release(tag_name=RC, prerelease=True))
        code, output = self.run_update(routes, env_extra={"QWEN4_RELEASE_TAG": RC})
        self.assertIsNone(code, output)
        self.assertEqual(self.calls, [PINNED, self.archive_url, self.sums_url])
        self.assertEqual((self.repo / "qwen4_fast_iq").read_bytes(), b"new-iq")
        self.assertEqual((self.repo / "VERSION").read_text(), "source")
        self.assertEqual(json.loads(self.state_file.read_text())["binary_release_repo"], "tarnik-ai/Tarnik")

    def test_pin_refuses_missing_mismatched_and_draft_without_fallback(self):
        with urllib.error.HTTPError(PINNED, 404, "Not Found", {}, None) as missing:
            for response in (missing, TimeoutError("offline"), self.api_bytes(self.good_release()),
                             self.api_bytes(self.good_release(tag_name=RC, draft=True))):
                with self.subTest(response=response):
                    self.calls.clear()
                    code, output = self.run_update({PINNED: response}, env_extra={"QWEN4_RELEASE_TAG": RC})
                    self.assertEqual(code, 1, output)
                    self.assertEqual(self.calls, [PINNED])
                    self.assertFalse(list(self.repo.iterdir()))

    def test_shim_cannot_update_a_different_install_than_requested(self):
        other = self.root / "other"
        other.mkdir()
        for action in ("--check", "--force"):
            with self.subTest(action=action):
                code, output = self.run_update(self.good_routes(LATEST), [action], {"QWEN4_DIR": str(other)})
                self.assertEqual(code, 1, output)
                self.assertIn("QWEN4_DIR", output)
                self.assertIn(str(self.repo), output)
                self.assertFalse(self.calls)
                self.assertFalse(list(self.repo.iterdir()))
                self.assertFalse(list(other.iterdir()))
        code, output = self.run_update(self.good_routes(LATEST), ["--check"], {"QWEN4_DIR": str(other / ".." / "repo")})
        self.assertIsNone(code, output)
        self.assertIn(str(self.repo), output)
        self.assertEqual(self.calls, [LATEST])

    def test_stale_repo_cannot_change_default_and_explicit_repo_overrides_it(self):
        self.state_file.write_text('{"binary_release_repo":"old/fork"}')
        custom = "https://api.github.com/repos/mirror/builds/releases/latest"
        for url, env in ((LATEST, {}), (custom, {"QWEN4_REPO_OWNER": "mirror", "QWEN4_REPO_NAME": "builds"})):
            with self.subTest(url=url):
                self.calls.clear()
                code, output = self.run_update(self.good_routes(url), ["--check"], env)
                self.assertIsNone(code, output)
                self.assertEqual(self.calls, [url])

    def test_unbound_or_other_install_cannot_suppress_upgrade(self):
        for name in ("qwen4_fast", "qwen4_fast_iq"):
            (self.repo / name).write_bytes(b"old")
        for location in ({}, {"binary_release_root": str(self.root)}):
            with self.subTest(location=location):
                self.state_file.write_text(json.dumps(dict(binary_release_repo="tarnik-ai/Tarnik",
                                                          binary_release_tag="v9.9.9", **location)))
                self.calls.clear()
                code, output = self.run_update(self.good_routes(LATEST))
                self.assertIsNone(code, output)
                self.assertEqual(self.calls, [LATEST, self.archive_url, self.sums_url])
        self.calls.clear()
        code, output = self.run_update(self.good_routes(LATEST))
        self.assertIsNone(code, output)
        self.assertEqual(self.calls, [LATEST])

    def test_incompatible_release_refused_before_download(self):
        assets = self.good_release()["assets"]
        sm86 = dict(assets[0], name="qwen4_fast-linux-x86_64-sm86.tar.gz")
        for kw in (dict(prerelease=True), dict(draft=True), dict(assets=[sm86, assets[1]]),
                   dict(assets=[assets[0]]), dict(tag_name="")):
            for args in ([], ["--check"]):
                with self.subTest(release=kw, args=args):
                    self.calls.clear()
                    code, output = self.run_update({LATEST: self.api_bytes(self.good_release(**kw))}, args)
                    self.assertEqual(code, 1)
                    self.assertIn(FORK_RELEASES, output)
                    self.assertEqual(self.calls, [LATEST])

    def test_missing_sum_entry_refused(self):
        routes = self.good_routes(LATEST)
        routes[self.sums_url] = b""
        code, output = self.run_update(routes)
        self.assertEqual(code, 1)
        self.assertIn("SHA256SUMS.txt", output)
        self.assertFalse((self.repo / "qwen4_fast").exists())

    def good_routes(self, api_url, sha=None):
        sums = f"{sha or self.sha}  {self.asset_name}\n".encode()
        return {
            api_url: self.api_bytes(self.good_release()),
            self.archive_url: self.archive,
            self.sums_url: sums,
        }

    def test_custom_override_preserved_installs_verified_with_prev(self):
        (self.repo / "qwen4_fast").write_text("old\n")
        api_url = "https://example.test/custom/releases/latest"
        code, output = self.run_update(
            self.good_routes(api_url), env_extra={"QWEN4_RELEASE_API_URL": api_url, "GITHUB_TOKEN": "test-only"})
        self.assertIsNone(code, output)
        self.assertEqual(self.calls[0], api_url)
        self.assertEqual((self.repo / "qwen4_fast").read_bytes(), b"new-binary\n")
        self.assertEqual((self.repo / "qwen4_fast.prev").read_text(), "old\n")
        state = json.loads(self.state_file.read_text())
        self.assertEqual(state.get("binary_release_tag"), "v9.9.9")

    def test_update_rolls_back_files_and_previous_backups(self):
        self.archive = make_tarball(("THIRD_PARTY_NOTICES.md", b"added"))
        self.sha = hashlib.sha256(self.archive).hexdigest()
        original = {"qwen4_fast": b"old", "qwen4_fast.prev": b"older", "qwen4_fast_iq": b"old-iq"}
        for name, payload in original.items():
            (self.repo / name).write_bytes(payload)
        state = b'{"binary_release_tag":"v1"}'
        self.state_file.write_bytes(state)
        replace = os.replace
        for target in (self.repo / "qwen4_fast_iq", self.state_file):
            with self.subTest(target=target):
                def fail_swap(src, dst):
                    if Path(dst) == target:
                        self.assertEqual((self.repo / "qwen4_fast").read_bytes(), b"new-binary\n")
                        raise OSError("simulated swap failure")
                    replace(src, dst)

                with patch.object(scaffold.os, "replace", side_effect=fail_swap):
                    code, output = self.run_update(self.good_routes(LATEST))
                self.assertEqual(code, 1, output)
                self.assertIn("simulated swap failure", output)
                self.assertEqual(self.state_file.read_bytes(), state)
                self.assertEqual({p.name: p.read_bytes() for p in self.repo.iterdir()}, original)

    def test_failed_restore_keeps_original_outside_download_directory(self):
        dest = self.repo / "qwen4_fast"
        dest.write_bytes(b"original")
        replace = os.replace

        def fail_restore(src, dst):
            if Path(dst) == self.state_file or Path(src).parent.name.startswith(".qwen4_rollback_"):
                raise OSError("simulated failure")
            replace(src, dst)

        with patch.object(scaffold.os, "replace", side_effect=fail_restore):
            code, output = self.run_update(self.good_routes(LATEST))
        self.assertEqual(code, 1, output)
        recovery, = self.repo.glob(".qwen4_rollback_*")
        self.assertIn(str(recovery), output)
        self.assertEqual((recovery / dest.name).read_bytes(), b"original")
        self.assertFalse(self.state_file.exists())

    def test_rejects_duplicate_destination(self):
        self.archive = make_tarball(("subdir/qwen4_fast", b"duplicate"))
        self.sha = hashlib.sha256(self.archive).hexdigest()
        code, output = self.run_update(self.good_routes(LATEST))
        self.assertEqual(code, 1, output)
        self.assertFalse(list(self.repo.iterdir()))
        self.assertFalse(self.state_file.exists())

    def test_rejects_non_release_files_and_mislabeled_platform(self):
        for extra in (("deploy.sh", b"not a binary"), ("VERSION", b"2.3.4")):
            with self.subTest(extra=extra):
                self.archive = make_tarball(extra)
                routes = self.good_routes(LATEST, hashlib.sha256(self.archive).hexdigest())
                code, output = self.run_update(routes)
                self.assertEqual(code, 1, output)
                self.assertFalse(list(self.repo.iterdir()))

    def test_hash_mismatch_aborts_without_modifying_existing(self):
        (self.repo / "qwen4_fast").write_text("old\n")
        api_url = "https://example.test/custom/releases/latest"
        bad = "0" * 64
        code, output = self.run_update(
            self.good_routes(api_url, sha=bad),
            env_extra={"QWEN4_RELEASE_API_URL": api_url, "GITHUB_TOKEN": "test-only"})
        self.assertEqual(code, 1)
        self.assertEqual((self.repo / "qwen4_fast").read_text(), "old\n")

    def test_check_mode_stable_reports_update(self):
        url = LATEST
        code, output = self.run_update({url: self.api_bytes(self.good_release())}, ["--check"])
        self.assertIsNone(code, output)
        self.assertIn("v9.9.9", output)


if __name__ == "__main__":
    unittest.main()
