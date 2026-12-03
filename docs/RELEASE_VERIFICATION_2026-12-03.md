# Release verification — 2026-12-03

Build **49.45.53** of NanoScope 0.1.0 for Apple Silicon, built from commit `860aedf` on
`codex/beta-sweep-fixes` (pushed). It replaces build 49.36.34 (2026-12-02) in `/Applications`
and is published as GitHub release `v49.45.53`, the first release with a Windows ZIP.

| Item | Value |
|---|---|
| Build ID | `20261203T115309953060Z-860aedf4f934-dirty-c682cba4cbf2` |
| Built | 2026-12-03 11:53:09 UTC (build took 3 min 33 s) |
| Source SHA-256 | `c682cba4cbf27f303895f49d85921adad64d653ffd1adf756a62fa8645b5e881` |
| Executable SHA-256 | `7bb988f0c2114eb2ffffda3574c96b3fbb96fba521bf5e48921280510c4eb218` |
| `dirty` | the application icon, which every build regenerates; restored afterwards, no source file differed from the commit |

## What is new since 49.36.34

- **On macOS, nothing in how the app behaves.** The app code differs from 49.36.34 only in the
  repair below, and the changed code takes its new paths on Windows only.
- **The Windows repair (`0aa0b91`, `860aedf`).** Three faults in how files are saved on Windows.
  They are why none of the three releases made since the Windows build was set up (v46.31.52,
  v46.45.9, v49.36.34) has a Windows ZIP: the same eight Windows tests failed on each.
  - *Clearing up after a crash.* The check for "is the NanoScope that left these working files
    still running" could not tell a finished program from a running one on Windows, so nothing
    was ever cleared up; and, as Python carries that check out on Windows, it could end the
    program it asked about. NanoScope now asks Windows directly (`nanoscope/core/_win32.py`).
  - *A write that failed part-way* could leave its working copy beside the file it was meant to
    replace. It is now removed with the failure when the failed write was all that still had it
    open.
  - *A changed model file could be taken for unchanged* when it was rewritten at the same size
    with its modified time put back. NanoScope now reads the file system's own change time
    there, and computes the model's SHA-256 every time where the drive reports none.

The full list is under *Unreleased* in `CHANGELOG.md`.

## Outputs

| File | Size | SHA-256 |
|---|---|---|
| `dist/NanoScope-0.1.0-arm64.dmg` | 427,245,024 bytes | `2a02a7c77ff2587564960c044cfec8ff70e8d61efec2a24983c3a9f7536cd5a4` |
| `dist/NanoScope.app` | 1.4 GB | executable as above |

No earlier build was kept, as the owner asked on 2026-11-11: `build_app.sh` removed the
49.36.34 app and DMG from `dist/`, and the installed app was replaced directly, so there is no
local rollback copy.

## Build and checks

- **Environment.** The same private, no-download environment as the 2026-12-02 build, with the
  PySide6 6.9.3 overlay on `PYTHONPATH`: `build_identity.py --check-environment` reported 76
  packages and no compatibility issues (Python 3.11.7, PyInstaller 6.21.0).
- **Command.** `packaging/build_app.sh` (full: icon, freeze, verify, sign, DMG), exit 0.
- **Identity.** The record inside the app names commit `860aedf` in full, and its source digest
  equals the digest recomputed on the working tree as it was built. The names the repair added
  were found in the frozen archive inside the executable, with those of the build before it
  (six modules, 21 of 21 names).
- **Integrity.** `verify_bundle.py` passed inside the build; `codesign --verify --deep --strict`
  passes; signature is ad-hoc (not notarized); `hdiutil verify` reports the DMG checksum VALID.
- **Tests.** On a clean clone at `860aedf`, one process per file: the whole suite, 906 files,
  none failing (16,258 tests passed; 63 files that name real recordings were not run). 891
  files passed in the suite run. The other 15 passed when run alone: the Mac slept with its lid
  closed for most of the night, so seven files that ran across a sleep failed on timeouts, and
  eight ended in the intermittent segmentation fault known from earlier suite runs (one of
  them once more when run alone; it passed on the next attempt).
- **Tests under the shipped Qt.** The suite runs with PySide6 6.11.1 and the app ships 6.9.3, so
  the two test files added or changed since build 49.36.34 and two more that cover the changed
  code were run again in the build environment: 95 tests passed in the four files, and 6 that
  only apply on Windows were skipped.
- **Self-test.** `--self-test`: 23 of 23 checks passed from `dist/` (35 s) and 23 of 23 again
  from `/Applications` after installing from the DMG (32 s). The ML and real-recording checks
  are skipped by design when no model or file is passed.

## Installation

`/Applications/NanoScope.app` was replaced with the app copied out of the DMG (attached
read-only); the copy's signature was verified before the old app was removed, and its
`_build_info.json` names the build ID above. The guide inside the installed app is identical
to `docs/USER_GUIDE.md` at the commit, and the DMG's `INSTALL.txt` to `packaging/INSTALL.txt`.

## GitHub release

`v49.45.53` was published on 2026-12-03 at 12:02:20 UTC, with its tag on `860aedf`, and is
marked Latest. It was made as a draft first: GitHub's SHA-256 and size of each of the three
uploaded files (`NanoScope-49.45.53-arm64.dmg`, `INSTALL.txt`, `SHA256SUMS.txt`) equalled the
local file's before it was published.

## Windows ZIP

Publishing started GitHub's Windows workflow on the release's tag (run 47101680012), and all
three of its jobs succeeded, for the first time on a release. The run that the tag's push
starts (47101681486) passed too.

- **Tests.** 1,401 passed, none failed, 36 skipped, on `860aedf`: the 89 test files the Windows
  job covers (core, file I/O, packaging and recovery).
- **Build.** `NanoScope.exe` was built and passed its self-test (23 of 23 checks) on the
  Windows machine before it was zipped.
- **Upload.** `NanoScope-49.45.53-win64.zip` (570,700,429 bytes, SHA-256
  `993be40c91fb17f9f5b9d11318412af371aba2f4ac353dedf38a07c0ccc2c5c5`) was attached and its line
  added to the release's `SHA256SUMS.txt`. Both lines of the published file equal GitHub's own
  SHA-256 of the DMG and of the ZIP, and the Mac check in the release notes
  (`shasum -a 256 -c --ignore-missing SHA256SUMS.txt`) passes with the published file.
- **Contents**, read from the ZIP's directory on GitHub without downloading the ZIP:
  `NanoScope.exe` and `_internal/` at the top level, 2,456 files, 1,638 MB unpacked. The build
  record inside names commit `860aedf` in full, a clean working tree, build ID
  `20261203T120508264425Z-860aedf4f934-8cdadf9b6cf0` and bundle version **49.45.65**. The
  bundle version counts minutes and the Windows program was built twelve minutes after the Mac
  app, so its About window shows a number other than the release's.
- **Source identity.** The ZIP's source digest (`8cdadf9b6cf0…`) was reproduced on the Mac from
  a clean clone of `860aedf` checked out with Windows line endings and hashed in Windows file
  order. It cannot equal the Mac app's: the digest follows the platform's line endings (eight
  packaging text files) and file order, and the Mac build's includes the regenerated icon.

The release was then retitled "NanoScope 49.45.53 — Apple Silicon and Windows", and its notes
were changed to name the ZIP as present and to give the Windows build's numbers.

## Manual and guide

The illustrated manual was not rebuilt, at the owner's word on 2026-11-12: it is still edition
2026-11-11 and names build 46.31.52. The written guide that Help ▸ User guide… opens is
unchanged from 49.36.34: it still does not describe **Edges** and **Rejoin after a step**;
their tooltips do.

## Not verified or not updated for this build

- The Windows program in use: it was built, tested and self-tested on GitHub's Windows machine
  only. Nobody has run it by hand, and the ZIP was not downloaded or unpacked here.
- The SanDisk kits: the drive was not mounted.
- Notarization: not done (ad-hoc signature only; users click Open Anyway).
- Interactive use on the real display: the checks ran offscreen and through the self-test.
- The general `CI` workflow on GitHub: it has never started a job, because its file is invalid,
  so the red mark it leaves on this commit says nothing about the code. The Windows workflow is
  a separate file and does run.
