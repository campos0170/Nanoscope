"""Capture an immutable, path-free build record and scoped dependency inventory.

Used by both PyInstaller specs. Importing this module does not generate files,
import Qt/TensorFlow, install dependencies, or change the environment.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tomllib

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent
OPTIONAL_RUNTIME = ("tensorflow", "tensorflow-macos", "keras", "numba")
BUILD_TOOLS = ("pyinstaller", "pyinstaller-hooks-contrib", "setuptools", "wheel", "pillow")
#: The tag of the release a build is made to join (``v49.45.53``). GitHub's Windows build sets it
#: (.github/workflows/windows-build.yml); a build made before its release exists, as the macOS
#: one is, leaves it unset.
RELEASE_TAG_VARIABLE = "NANOSCOPE_RELEASE_TAG"


def marketing_version(root=ROOT):
    tree = ast.parse((Path(root) / "nanoscope" / "_version.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, str) and len(value.split(".")) == 3 and all(p.isdigit() for p in value.split(".")):
                return value
    raise ValueError("No three-component marketing version in nanoscope/_version.py")


def source_digest(root=ROOT):
    """Hash packaged application/build inputs, including uncommitted source files.

    Excludes caches, prior builds and generated metadata. This identifies source
    inputs, not a bit-for-bit binary reproducibility claim.
    """
    root = Path(root)
    paths = [root / "pyproject.toml"]
    for directory in (root / "nanoscope", root / "packaging"):
        paths.extend(p for p in directory.rglob("*") if p.is_file()
                     and not any(part in {"__pycache__", ".DS_Store"} for part in p.parts)
                     and p.suffix not in {".pyc", ".pyo"} and p.name != "_build_info.json")
    digest = hashlib.sha256()
    for path in sorted(paths):
        if path.is_symlink():
            raise ValueError("Source inputs must not contain symlinks")
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big")); digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big")); digest.update(content)
    return digest.hexdigest()


def _git(root, *args):
    try:
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                                text=True, timeout=10, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment_manifest(root=ROOT, *, distribution=metadata.distribution):
    """Transitive runtime closure only, plus separately identified build tools.

    Metadata versions/requirements only: never direct_url.json, installer paths,
    the full Conda environment, credentials, or shell environment variables.
    A captured environment is not represented as solver-valid when it is not.
    """
    project = tomllib.loads((Path(root) / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    required = list(project["dependencies"])
    optional, missing_optional = [], []
    for name in OPTIONAL_RUNTIME:
        try:
            distribution(name)
        except metadata.PackageNotFoundError:
            missing_optional.append(name)
        else:
            optional.append(name)
    queue = [(requirement, "application") for requirement in required]
    queue += [(name, "optional runtime") for name in optional]
    packages, requirements, issues, seen = {}, {}, set(), set()
    environment = default_environment()
    environment["extra"] = ""
    while queue:
        raw, parent = queue.pop()
        req = Requirement(raw)
        if req.marker is not None and not req.marker.evaluate(environment):
            continue
        name = canonicalize_name(req.name)
        if req.url:
            issues.add(f"{parent} declares a direct-URL dependency for {name}; URL not retained")
        try:
            dist = distribution(req.name)
        except metadata.PackageNotFoundError:
            issues.add(f"{parent} requires {name}, which is not installed")
            continue
        version = dist.version
        if req.specifier and not req.specifier.contains(version, prereleases=True):
            issues.add(f"{parent} requires {name}{req.specifier}; installed {version}")
        packages[name] = version
        if name in seen:
            continue
        seen.add(name)
        children = dist.requires or []
        requirements[name] = sorted({canonicalize_name(Requirement(child).name) for child in children
                                     if Requirement(child).marker is None or Requirement(child).marker.evaluate(environment)})
        queue.extend((child, name) for child in children)
    tools = {}
    for name in BUILD_TOOLS:
        try:
            tools[name] = distribution(name).version
        except metadata.PackageNotFoundError:
            pass
    return {"schema_version": 1,
            "captured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "python": platform.python_version(),
            "platform": platform.system(), "platform_release": platform.release(),
            "architecture": platform.machine(), "packages": dict(sorted(packages.items())),
            "runtime_roots": sorted(canonicalize_name(Requirement(r).name) for r in required),
            "optional_runtime_present": optional, "optional_runtime_absent": missing_optional,
            "requirements": dict(sorted(requirements.items())), "build_tools": dict(sorted(tools.items())),
            "compatibility_issues": sorted(issues),
            "reproduction_scope": "Captured installed versions for this platform/Python; compatibility notes must be resolved before claiming a clean solver-reproducible environment. No upgrades were performed."}


def require_build_environment(root=ROOT, *, distribution=metadata.distribution):
    """Refuse a release build with missing ML support or incompatible dependencies.

    TensorFlow is optional for a source-only installation, but both release specs
    ship the ML detector. A successful import of the UI must not conceal a missing
    detector backend or an incompatible TensorFlow/Keras pair.
    """
    manifest = environment_manifest(root, distribution=distribution)
    issues = list(manifest["compatibility_issues"])
    packages = manifest["packages"]
    if not {"tensorflow", "tensorflow-macos"}.intersection(packages):
        issues.append("release builds require TensorFlow (tensorflow or tensorflow-macos)")
    if "keras" not in packages:
        issues.append("release builds require keras")
    if issues:
        raise ValueError("Refusing to build an incompatible runtime:\n  - "
                         + "\n  - ".join(sorted(set(issues)))
                         + "\nUse an isolated environment matching the validated release constraints.")
    return manifest


def bundle_version(now):
    """A UTC-minute ordinal within Apple's conservative 4/2/2 digit limits.

    Separate-minute builds sort monotonically if the clock is correct. Builds
    in one minute share this number; the full build_id provides finer identity.
    Fail rather than wrapping the ordinal if its finite range is exhausted.
    """
    if now.tzinfo is None:
        raise ValueError("Build time must include a time zone")
    elapsed = now.astimezone(timezone.utc) - datetime(2026, 1, 1, tzinfo=timezone.utc)
    minute = elapsed.days * 1440 + elapsed.seconds // 60
    ordinal = minute + 10000  # Apple requires a positive first component.
    if minute < 0 or ordinal >= 100000000:
        raise ValueError("Build time is outside the supported CFBundleVersion epoch")
    return f"{ordinal // 10000}.{ordinal // 100 % 100}.{ordinal % 100}"


def release_bundle_version(tag, now):
    """The bundle version that a release's tag names, or None when it names none.

    A release is tagged with the bundle version of the build it was made from (``v49.45.53``).
    That number counts UTC minutes, so a build made later to join the same release (GitHub
    builds the Windows program once the release is published) would carry another: release
    49.45.53 shipped a Windows program that called itself 49.45.65, in its About window and in
    the projects it saved. Such a build takes the release's number instead.

    None, never an error, for a tag that is not such a number or that names a minute after
    ``now``. The build then keeps its own number, as every build did before; a refusal would
    cost the release its Windows download over a label.
    """
    match = re.fullmatch(r"v?([0-9]{1,4})\.([0-9]{1,2})\.([0-9]{1,2})", str(tag).strip())
    if match is None:
        return None
    named = tuple(int(part) for part in match.groups())
    own = tuple(int(part) for part in bundle_version(now).split("."))
    if named[0] < 1 or named > own:  # before the epoch, or a minute this build has not reached
        return None
    return ".".join(str(part) for part in named)


def create_build_record(root=ROOT, *, now=None, release_tag=None):
    """The record of one build. ``release_tag``: the release it is made to join, if any.

    A build for a release carries that release's bundle version and names the tag it took it
    from (``release_tag``, present only then); ``build_id`` and ``built_at_utc`` stay its own.
    """
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("Build time must include a time zone")
    now = now.astimezone(timezone.utc)
    commit = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=normal")
    digest = source_digest(root)
    stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
    record = {"schema_version": 1, "version": marketing_version(root),
              "build_id": f"{stamp}-{(commit or 'nogit')[:12]}-{'dirty-' if status else ''}{digest[:12]}",
              "bundle_version": bundle_version(now),
              "built_at_utc": now.isoformat(timespec="microseconds").replace("+00:00", "Z"),
              "git_commit": commit, "git_dirty": None if status is None else bool(status),
              "source_sha256": digest, "environment": environment_manifest(root)}
    released = release_bundle_version(release_tag, now) if release_tag else None
    if released is not None:
        record["bundle_version"] = released
        record["release_tag"] = str(release_tag).strip()
    return record


def write_build_record(root=ROOT, destination=None):
    """Write the record both specs embed. Reads the release to join from the environment."""
    root = Path(root)
    destination = Path(destination) if destination else root / "build" / "release-metadata"
    destination.mkdir(parents=True, exist_ok=True)
    release_tag = os.environ.get(RELEASE_TAG_VARIABLE, "").strip()
    record = create_build_record(root, release_tag=release_tag or None)
    path = destination / "_build_info.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if release_tag:  # one line in the build log, on stderr like PyInstaller's own
        took = ("taken from release " + release_tag if "release_tag" in record else
                f"this build's own: {release_tag!r} names no bundle version of this minute or an earlier one")
        try:
            print(f"build_identity: bundle version {record['bundle_version']}, {took}", file=sys.stderr)
        except (OSError, ValueError):  # a log that cannot be written must not stop a build
            pass
    return record, path


def write_windows_version_resource(record, destination, root=ROOT):
    version = str(record["version"])
    components = tuple(int(value) for value in version.split(".")) + (0,)
    if len(components) != 4 or any(value < 0 or value > 65535 for value in components):
        raise ValueError("Windows version components must fit unsigned 16-bit integers")
    template = (Path(root) / "packaging" / "resources" / "win_version_info.txt").read_text(encoding="utf-8")
    rendered = template.replace("@VERSION_TUPLE@", repr(components)).replace(
        "@APP_VERSION@", repr(version)).replace("@BUILD_ID@", repr(record["build_id"]))
    path = Path(destination) / "win_version_info.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered, encoding="utf-8")
    return path


def write_environment_capture(destination, root=ROOT):
    """Explicit maintenance action; never invoked by importing or opening About."""
    destination = Path(destination)
    manifest = environment_manifest(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pins = ["# Captured app runtime dependency closure; platform/Python and compatibility notes are in the companion JSON.",
            "# Not an assertion that this existing environment is solver-consistent. No upgrades performed."]
    pins.extend(f"{name}=={version}" for name, version in manifest["packages"].items())
    destination.with_suffix(".constraints.txt").write_text("\n".join(pins) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--capture-environment", type=Path)
    parser.add_argument("--check-environment", action="store_true")
    args = parser.parse_args()
    if args.version:
        print(marketing_version())
    elif args.check_environment:
        try:
            result = require_build_environment()
        except ValueError as exc:
            parser.exit(2, str(exc) + "\n")
        print(json.dumps({"packages": len(result["packages"]), "compatibility_issues": []}))
    elif args.capture_environment:
        result = write_environment_capture(args.capture_environment)
        print(json.dumps({"packages": len(result["packages"]), "compatibility_issues": result["compatibility_issues"]}, indent=2))
    else:
        result, path = write_build_record()
        print(result["build_id"])
