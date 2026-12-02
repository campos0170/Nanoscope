# Release verification — 2026-12-02

Build **49.36.34** of NanoScope 0.1.0 for Apple Silicon, built from commit `97dff78` on
`codex/beta-sweep-fixes` (pushed). It replaces build 46.45.9 (2026-11-12) in `/Applications`.

| Item | Value |
|---|---|
| Build ID | `20261202T203418599084Z-97dff785c3c3-dirty-65400c95d27a` |
| Built | 2026-12-02 20:34:18 UTC (build took 3 min 14 s) |
| Source SHA-256 | `65400c95d27a3a27d3d3b7c85fea3c62998686479728bad515dd15dbd9052386` |
| Executable SHA-256 | `4913bc1cdf749353bc26a6bcea7425b76c4f70874a3521ae39759aaaa85034a1` |
| `dirty` | the application icon, which every build regenerates; restored afterwards, no source file differed from the commit |

## What is new since 46.45.9

- **Two optional CUSUM settings (`97dff78`).** **Edges** (*Classic*, *Half level*, *Half own
  depth*) and **Rejoin after a step**, on the Detection tab's CUSUM page under **Threshold
  (h)**. Both are off by default, and with both off the detector is called as before and returns
  the same rows.
- **Suggest settings and upward events (`02cb172`).** **Suggest settings…** proposes thresholds
  for Schmitt or CUSUM from a limit on false events per minute. Several places that assumed
  downward events were corrected for events that go up: the Event gallery's *Same depth scale*
  no longer cuts them off, **Polarity ▸ Override** names the direction, a direction forced
  against what the recording shows is said, and Manual Study says when the events run against
  Event orientation. The ML detector was left as it is.
- **Fixes (`64b5cc7`).** A pinned Event waveforms figure can be updated after events are
  accepted, rejected, flagged or labelled; a Manual Study workspace saved before 2026-11-07 no
  longer opens with a false *Parameter drafts* note, and a Manual Study recording with excluded
  intervals no longer reads as edited; Detrend health no longer reports a false overshoot with
  the Override on *auto (measure)*; a new dwell-time histogram opens on a log x axis; a Manual
  Study exclusion typed in milliseconds is stored as typed; and layout cut-offs are fixed in the
  File Manager, the Noise page inspector, the Calibration tab, narrow selectors, the Figures
  list and the Response magnitude axis.

The full list is under *Unreleased* in `CHANGELOG.md`.

## Outputs

| File | Size | SHA-256 |
|---|---|---|
| `dist/NanoScope-0.1.0-arm64.dmg` | 424,830,791 bytes | `29b96703bee1beb12499df2e28b780038e8bc6f41f640dacd205c19f2eb61c4a` |
| `dist/NanoScope.app` | 1.4 GB | executable as above |

No earlier build was kept, as the owner asked on 2026-11-11: `dist/` was empty before the build,
and the installed app was replaced directly, so there is no local rollback copy.

## Build and checks

- **Environment.** The same private, no-download environment as the 2026-11-12 build, with the
  PySide6 6.9.3 overlay on `PYTHONPATH`: `build_identity.py --check-environment` reported 76
  packages and no compatibility issues (Python 3.11.7, TensorFlow 2.19.0, Keras 3.12.0,
  PyInstaller 6.21.0, matplotlib 3.10.0, pyqtgraph 0.14.0).
- **Command.** `packaging/build_app.sh` (full: icon, freeze, verify, sign, DMG), exit 0.
- **Identity.** The record inside the app names commit `97dff78` in full, and its source digest
  equals the digest recomputed on the working tree as it was built. The names the last commit
  added were found in the frozen archive inside the executable (`detect_cusum`, `modules` and
  `panels`: 12 of 12).
- **Integrity.** `verify_bundle.py` passed inside the build; `codesign --verify --deep --strict`
  passes; signature is ad-hoc (not notarized); `hdiutil verify` reports the DMG checksum VALID.
- **Tests.** On a tree with the same files as `97dff78`, one process per file: the whole suite,
  905 files, none failing (63 files that name real recordings were not run); five files that
  crashed at start-up under load passed when run alone. That run was before the last two-line
  change to what a table records; the 210 test files that touch detection or read a table's
  recorded settings were run again after it, all passing (two crashed under load and passed
  alone). The detector also reproduces the tables of the synthetic edge-case benchmark row for
  row (968 of 968 tables, 44 cases).
- **Tests under the shipped Qt.** The suite runs with PySide6 6.11.1 and the app ships 6.9.3, so
  the test files added or changed since build 46.45.9 were run again in the build environment:
  1,711 tests in 41 files, all passing. A 42nd changed file names real recordings and was not
  run.
- **Self-test.** `--self-test`: 23 of 23 checks passed from `dist/` (32 s) and 23 of 23 again
  from `/Applications` after installing from the DMG (31 s). The ML and real-recording checks
  are skipped by design when no model or file is passed.

## Installation

`/Applications/NanoScope.app` was replaced with the app copied out of the DMG (attached
read-only); the copy's signature was verified before the old app was removed, and its
`_build_info.json` names the build ID above. The guide inside the installed app is identical
to `docs/USER_GUIDE.md` at the commit, and the DMG's `INSTALL.txt` to `packaging/INSTALL.txt`.

## Manual and guide

The illustrated manual was not rebuilt, at the owner's word on 2026-11-12: it is still edition
2026-11-11 and names build 46.31.52. The written guide that Help ▸ User guide… opens does not
describe **Edges** and **Rejoin after a step** yet; their tooltips do.

## Not verified or not updated for this build

- The SanDisk kits: the drive was not mounted.
- A GitHub Release: none was made for this build; v46.45.9 is the latest one published.
- The Windows ZIP, which GitHub Actions builds: not checked from here.
- Notarization: not done (ad-hoc signature only; users click Open Anyway).
- Interactive use on the real display: the checks ran offscreen and through the self-test.
