"""Build identity is immutable, scoped, and excludes user data and machine paths."""
from datetime import datetime, timedelta, timezone
import importlib.util
from importlib import metadata
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from nanoscope import __version__
from nanoscope.build_info import diagnostic_summary

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("nanoscope_packaging_build_identity", ROOT / "packaging/build_identity.py")
identity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(identity)


def test_one_marketing_version_source():
    import tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert identity.marketing_version() == __version__ == "0.1.0"
    assert "version" not in project["project"]
    assert project["tool"]["setuptools"]["dynamic"]["version"]["attr"] == "nanoscope._version.__version__"
    for filename in ("NanoScope.spec", "NanoScope-win.spec", "build_app.sh", "build_app.ps1"):
        assert 'APP_VERSION = "0.1.0"' not in (ROOT / "packaging" / filename).read_text()


@pytest.fixture
def source(tmp_path):
    (tmp_path / "nanoscope").mkdir()
    (tmp_path / "packaging").mkdir()
    (tmp_path / "nanoscope/_version.py").write_text('__version__ = "0.1.0"\n')
    (tmp_path / "nanoscope/example.py").write_text("value = 1\n")
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["top>=1"]\n')
    return tmp_path


def test_source_digest_tracks_code_not_prior_builds_or_private_files(source):
    original = identity.source_digest(source)
    (source / "build").mkdir()
    (source / "build/private-recording.csv").write_text("private")
    (source / "nanoscope/_build_info.json").write_text("old generated record")
    assert identity.source_digest(source) == original
    (source / "nanoscope/example.py").write_text("value = 2\n")
    assert identity.source_digest(source) != original


def test_scoped_transitive_inventory_records_incompatibility_without_private_urls(source, monkeypatch):
    monkeypatch.setattr(identity, "OPTIONAL_RUNTIME", ())
    monkeypatch.setattr(identity, "BUILD_TOOLS", ())
    distributions = {
        "top": SimpleNamespace(version="1.0", requires=["bottom>=2", "unused; python_version>'9'"]),
        "bottom": SimpleNamespace(version="1.0", requires=[]),
        "unrelated-anaconda-tool": SimpleNamespace(version="9.0", requires=[]),
    }
    def lookup(name):
        if name not in distributions:
            raise metadata.PackageNotFoundError(name)
        return distributions[name]
    manifest = identity.environment_manifest(source, distribution=lookup)
    assert manifest["packages"] == {"bottom": "1.0", "top": "1.0"}
    assert manifest["compatibility_issues"] == ["top requires bottom>=2; installed 1.0"]
    assert str(source) not in json.dumps(manifest)
    assert "unrelated-anaconda-tool" not in json.dumps(manifest)


@pytest.mark.parametrize("ml", ["tensorflow", "tensorflow-macos"])
def test_release_preflight_accepts_either_compatible_tensorflow_distribution(source, monkeypatch, ml):
    monkeypatch.setattr(identity, "BUILD_TOOLS", ())
    distributions = {
        "top": SimpleNamespace(version="1.0", requires=[]),
        ml: SimpleNamespace(version="2.19.0", requires=["keras>=3.5"]),
        "keras": SimpleNamespace(version="3.12.0", requires=[]),
    }
    def lookup(name):
        if name not in distributions:
            raise metadata.PackageNotFoundError(name)
        return distributions[name]
    assert identity.require_build_environment(source, distribution=lookup)["compatibility_issues"] == []


def test_release_preflight_refuses_missing_ml_backend_and_bad_dependency_pair(source, monkeypatch):
    monkeypatch.setattr(identity, "BUILD_TOOLS", ())
    distributions = {"top": SimpleNamespace(version="1.0", requires=[])}
    def lookup(name):
        if name not in distributions:
            raise metadata.PackageNotFoundError(name)
        return distributions[name]
    with pytest.raises(ValueError, match="release builds require TensorFlow"):
        identity.require_build_environment(source, distribution=lookup)
    distributions.update({
        "tensorflow-macos": SimpleNamespace(version="2.15.0", requires=["keras>=2.15,<2.16"]),
        "keras": SimpleNamespace(version="3.12.0", requires=[]),
    })
    with pytest.raises(ValueError, match="keras<2.16,>=2.15"):
        identity.require_build_environment(source, distribution=lookup)


def test_build_record_uses_build_time_and_source_not_only_marketing_version(source, monkeypatch):
    monkeypatch.setattr(identity, "_git", lambda root, *args: "a" * 40 if args[0] == "rev-parse" else " M nanoscope/example.py")
    monkeypatch.setattr(identity, "environment_manifest", lambda root: {"packages": {}})
    record = identity.create_build_record(source, now=datetime(2026, 9, 11, 13, 15, 21, 123456, tzinfo=timezone.utc))
    other = identity.create_build_record(source, now=datetime(2026, 9, 11, 13, 16, 22, 123456, tzinfo=timezone.utc))
    assert record["git_dirty"] is True
    assert record["git_commit"] == "a" * 40
    assert record["source_sha256"] == identity.source_digest(source)
    assert record["bundle_version"] != other["bundle_version"]
    assert record["build_id"] != other["build_id"]
    assert len(record["bundle_version"].split(".")) == 3
    assert all(component.isdigit() for component in record["bundle_version"].split("."))
    assert str(source) not in json.dumps(record)
    assert "example.py" not in json.dumps(record)


def test_bundle_version_obeys_apple_component_limits_and_ordering():
    epoch = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for minute in (0, 1, 99, 100, 9999, 10000, 99989998):
        first = identity.bundle_version(epoch + timedelta(minutes=minute))
        second = identity.bundle_version(epoch + timedelta(minutes=minute + 1))
        components = first.split(".")
        assert all(part.isdigit() for part in components)
        assert all(len(part) <= limit for part, limit in zip(components, (4, 2, 2)))
        assert 1 <= int(components[0]) <= 9999
        assert all(0 <= int(part) <= 99 for part in components[1:])
        assert tuple(map(int, first.split("."))) < tuple(map(int, second.split(".")))
    assert identity.bundle_version(epoch) == "1.0.0"
    with pytest.raises(ValueError, match="epoch"):
        identity.bundle_version(epoch - timedelta(seconds=1))
    with pytest.raises(ValueError, match="epoch"):
        identity.bundle_version(epoch + timedelta(minutes=99990000))


def test_same_minute_builds_have_fine_grained_id_not_unique_bundle_number(source, monkeypatch):
    monkeypatch.setattr(identity, "_git", lambda *args: None)
    monkeypatch.setattr(identity, "environment_manifest", lambda root: {})
    instant = datetime(2026, 9, 11, 13, 15, 21, 123456, tzinfo=timezone.utc)
    first = identity.create_build_record(source, now=instant)
    second = identity.create_build_record(source, now=instant + timedelta(microseconds=1))
    assert first["bundle_version"] == second["bundle_version"]
    assert first["build_id"] != second["build_id"]


#: The two builds of release v49.45.53: the Mac app, and the Windows program GitHub built for it
#: twelve minutes later, which called itself 49.45.65.
MAC_BUILD = datetime(2026, 12, 3, 11, 53, 9, 953060, tzinfo=timezone.utc)
WINDOWS_BUILD = datetime(2026, 12, 3, 12, 5, 8, 264425, tzinfo=timezone.utc)


def test_a_build_for_a_release_carries_the_releases_number_and_its_own_identity(source, monkeypatch):
    monkeypatch.setattr(identity, "_git", lambda *args: None)
    monkeypatch.setattr(identity, "environment_manifest", lambda root: {})
    assert identity.bundle_version(MAC_BUILD) == "49.45.53"
    assert identity.bundle_version(WINDOWS_BUILD) == "49.45.65"
    plain = identity.create_build_record(source, now=WINDOWS_BUILD)
    joined = identity.create_build_record(source, now=WINDOWS_BUILD, release_tag="v49.45.53")
    assert plain["bundle_version"] == "49.45.65"
    assert "release_tag" not in plain
    assert joined["bundle_version"] == "49.45.53"
    assert joined["release_tag"] == "v49.45.53"
    # Nothing else moves: the build keeps its own time, its own id and its own source digest.
    assert joined["built_at_utc"] == "2026-12-03T12:05:08.264425Z"
    assert joined["build_id"].startswith("20261203T120508264425Z-")
    assert ({key: value for key, value in joined.items() if key not in ("bundle_version", "release_tag")}
            == {key: value for key, value in plain.items() if key != "bundle_version"})
    assert identity.create_build_record(source, now=WINDOWS_BUILD, release_tag=None) == plain
    assert identity.create_build_record(source, now=WINDOWS_BUILD, release_tag="") == plain
    assert identity.create_build_record(source, now=WINDOWS_BUILD, release_tag="  v49.45.53\n") == joined


@pytest.mark.parametrize("tag, number", [
    ("v49.45.53", "49.45.53"),
    ("49.45.53", "49.45.53"),          # the tag without its "v"
    ("  v49.45.53\n", "49.45.53"),
    ("v49.45.65", "49.45.65"),         # the very minute of this build
    ("v49.45.09", "49.45.9"),          # zeros a bundle version is never written with
    ("v1.0.0", "1.0.0"),               # the first minute there is
    ("v49.45.66", None),               # a minute this build has not reached
    ("v49.46.0", None),
    ("v2026.12.3", None),              # a date is not a build number
    ("v0.2.0", None),                  # before the first minute: a marketing version, say
    ("V49.45.53", None),               # the workflow strips a lower-case "v" only
    ("v49.45", None),
    ("v49.45.53.1", None),
    ("v49.45.530", None),
    ("v49.44.530", None),              # an earlier build by its order, but no bundle version
    ("v48.100.1", None),
    ("v00049.45.53", None),
    ("v49.-1.53", None),
    ("v49.45.53-rc1", None),
    ("v\u0664\u0669.\u0664\u0665.\u0665\u0663", None),   # digits to Python, but not ASCII ones
    ("nightly", None),
    ("", None),
])
def test_only_a_tag_that_names_a_build_no_later_than_this_one_is_taken(tag, number):
    assert identity.release_bundle_version(tag, WINDOWS_BUILD) == number


def test_a_tag_that_names_no_build_leaves_the_build_its_own_number(source, monkeypatch):
    monkeypatch.setattr(identity, "_git", lambda *args: None)
    monkeypatch.setattr(identity, "environment_manifest", lambda root: {})
    plain = identity.create_build_record(source, now=WINDOWS_BUILD)
    for tag in ("nightly", "v49.45.66", "v2026.12.3", "v0.2.0"):
        assert identity.create_build_record(source, now=WINDOWS_BUILD, release_tag=tag) == plain


def test_the_build_reads_the_release_to_join_from_its_environment(source, monkeypatch, capsys):
    monkeypatch.setattr(identity, "_git", lambda *args: None)
    monkeypatch.setattr(identity, "environment_manifest", lambda root: {})
    # "v1.0.0" is the first minute of the epoch, so it is earlier than any clock this can run on.
    monkeypatch.setenv(identity.RELEASE_TAG_VARIABLE, " v1.0.0 ")
    record, path = identity.write_build_record(source)
    assert path == source / "build" / "release-metadata" / "_build_info.json"
    assert json.loads(path.read_text(encoding="utf-8")) == record
    assert record["bundle_version"] == "1.0.0"
    assert record["release_tag"] == "v1.0.0"
    assert "bundle version 1.0.0, taken from release v1.0.0" in capsys.readouterr().err

    # A tag that names no build is said in the build log, and changes nothing in the record.
    monkeypatch.setenv(identity.RELEASE_TAG_VARIABLE, "nightly")
    record, _ = identity.write_build_record(source)
    assert "release_tag" not in record
    assert record["bundle_version"] != "1.0.0"
    said = capsys.readouterr().err
    assert "this build's own" in said and "'nightly'" in said

    # No release (the macOS build, and a plain Windows build, where the variable is set but
    # empty): the build's own number, and not a word.
    for setting in ("", "   ", None):
        if setting is None:
            monkeypatch.delenv(identity.RELEASE_TAG_VARIABLE)
        else:
            monkeypatch.setenv(identity.RELEASE_TAG_VARIABLE, setting)
        record, _ = identity.write_build_record(source)
        assert "release_tag" not in record
        assert record["bundle_version"] != "1.0.0"
        captured = capsys.readouterr()
        assert captured.err == "" and captured.out == ""


@pytest.mark.parametrize("failure", [BrokenPipeError(32, "Broken pipe"),
                                     ValueError("I/O operation on closed file")])
def test_a_build_log_that_cannot_be_written_does_not_stop_the_build(source, monkeypatch, failure):
    monkeypatch.setattr(identity, "_git", lambda *args: None)
    monkeypatch.setattr(identity, "environment_manifest", lambda root: {})

    class Unwritable:
        def write(self, text):
            raise failure

        def flush(self):
            raise failure

    for tag in ("v1.0.0", "nightly"):  # a tag that is taken, and one that is not: both are said
        monkeypatch.setenv(identity.RELEASE_TAG_VARIABLE, tag)
        with monkeypatch.context() as patch:
            patch.setattr(sys, "stderr", Unwritable())
            record, path = identity.write_build_record(source)
        assert json.loads(path.read_text(encoding="utf-8")) == record
        assert record.get("release_tag") == ("v1.0.0" if tag == "v1.0.0" else None)


def test_the_windows_workflow_names_the_release_to_the_build_and_to_nothing_else():
    """The build job is told the release; the tests are not, or a release run would test another
    program than a branch run does."""
    text = (ROOT / ".github/workflows/windows-build.yml").read_text(encoding="utf-8")
    jobs = "\n" + text.split("\njobs:\n", 1)[1]
    assert jobs.index("\n  test:\n") < jobs.index("\n  build:\n") < jobs.index("\n  attach:\n")
    before_build, rest = jobs.split("\n  build:\n", 1)
    build, attach = rest.split("\n  attach:\n", 1)
    setting = f"      {identity.RELEASE_TAG_VARIABLE}: ${{{{ github.event.release.tag_name || inputs.release_tag }}}}\n"
    assert build.count(setting) == 1
    # At the job's own level, before its steps: every step of the build sees it.
    assert build.index("\n    env:\n") < build.index(setting) < build.index("\n    steps:\n")
    assert text.count(identity.RELEASE_TAG_VARIABLE) == 1
    # The same release the ZIP is attached to.
    assert "  RELEASE_TAG: ${{ github.event.release.tag_name || inputs.release_tag }}\n" in text.split("\njobs:\n", 1)[0]


def test_unknown_git_is_not_reported_clean(source, monkeypatch):
    monkeypatch.setattr(identity, "_git", lambda *args: None)
    monkeypatch.setattr(identity, "environment_manifest", lambda root: {})
    assert identity.create_build_record(source)["git_dirty"] is None


def test_diagnostics_allowlist_excludes_user_paths_and_logs():
    secret = "/Users/private/science/recording.abf"
    text = diagnostic_summary({"version": "0.1.0", "build_id": "test-build", "git_dirty": False,
                               "project_path": secret, "recordings": [secret], "logs": secret,
                               "environment": {"packages": {}, "installer_path": secret}})
    assert secret not in text
    assert sys.executable not in text
    assert "Source working tree: clean" in text
    assert "Local diagnostic summary only" in text


def test_windows_resource_uses_same_marketing_version_and_build_id(tmp_path):
    resource = identity.write_windows_version_resource({"version": "0.1.0", "build_id": "2026-test-build"}, tmp_path)
    text = resource.read_text()
    compile(text, "version_resource", "eval")
    assert "@APP_VERSION@" not in text
    assert "2026-test-build" in text
    assert "filevers=(0, 1, 0, 0)" in text


def test_both_specs_embed_the_generated_build_record():
    for filename in ("NanoScope.spec", "NanoScope-win.spec"):
        text = (ROOT / "packaging" / filename).read_text()
        assert "write_build_record(ROOT)" in text
        assert '(str(BUILD_RECORD_PATH), "nanoscope")' in text
    assert '"CFBundleVersion": BUILD_RECORD["bundle_version"]' in (ROOT / "packaging/NanoScope.spec").read_text()
