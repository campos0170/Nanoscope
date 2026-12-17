# Release verification — 2026-12-16

Build **51.40.60** of NanoScope 0.1.0 for Apple Silicon, built from commit `ffe2daa` on
`codex/beta-sweep-fixes` (pushed). It replaces build 49.45.53 (2026-12-03) in `/Applications`
and is published as GitHub release `v51.40.60`, with a Windows ZIP.

| Item | Value |
|---|---|
| Build ID | `20261217T010032200582Z-ffe2daa70cf5-dirty-583aeb8404b4` |
| Built | 2026-12-17 01:00:32 UTC (build took 3 min 17 s) |
| Source SHA-256 | `583aeb8404b40fe32ef72488fa0fb3fb58685e63af306beecac8f39dae5d5853` |
| Executable SHA-256 | `5cff9b86467e369655f48d1501d99b6f330a84e018fb2e1ed05b7eaac9e0747e` |
| `dirty` | the application icon, which every build regenerates; restored afterwards, no source file differed from the commit |

## What is new since 49.45.53

Three commits, each with its `CHANGELOG.md` entry, all in answer to one thing: a folder of
Yokogawa Xviewer CSV exports that the app would not open.

- **The reader (`edc6f1f`).** An Xviewer export begins with the recorder's own keyed header
  block, whose rows hold a different number of fields than the data below them, so the
  raggedness guard in `nanoscope/io/text.py` refused an intact two-channel trace as *"an
  event-table export … Event tables land in v2"*. The block is now taken off before the guards
  run and read: `HResolution` gives the rate as declared, `BlockSize` the exact sample count,
  `HUnit` the time unit, `TraceName` the channel names, `VUnit` their units. It is recognised
  only on at least four leading rows, every one keyed with a known field, and only with both
  `TraceName` and `HResolution` present.
- **The locked sentence (`bfd268c`).** With no current channel, CALIBRATE, FILTER and DETECT
  locked with "No current channel on this recording to detect on." and named nothing to do
  about it. The sentence and the calibration chip's tooltip now end with *Set "Treat this
  channel as: current" on the Calibration tab to say which channel it is.*, in one spelling
  (`DECLARE_THE_CURRENT`) shared by both surfaces, and withheld where it cannot help: nothing
  open, or every channel dead.
- **Apply to N matching… (`ffe2daa`).** A new button beside **Apply** on the Calibration tab
  puts the channel's gain, offset, units and kind override on the same channel of every other
  open recording whose channels match exactly. It commits through `_commit` — the single
  `set_calibration` caller the AST guard pins — emits `commitStarting` per recording so each
  is undoable on its own, keeps each target's own note, and skips (naming them) recordings
  whose saved calibration file the write would delete.

## Outputs

| File | Size | SHA-256 |
|---|---|---|
| `dist/NanoScope-0.1.0-arm64.dmg` | 425,247,268 bytes | `cacd890e8b73b9b1a9980c656446ee73dc17bf5df97d4fd3521ded5f11dc9003` |
| `dist/NanoScope.app` | 1.4 GB | executable as above |

No earlier build was kept, as the owner asked on 2026-11-11: `dist/` was emptied before this
build and the installed app was replaced directly, so there is no local rollback copy.

## Build and checks

- **Environment.** The same private, no-download environment as the 2026-12-03 build, with the
  PySide6 6.9.3 overlay on `PYTHONPATH`: `build_identity.py --check-environment` reported 76
  packages and no compatibility issues (Python 3.11.7, PyInstaller 6.21.0).
- **Command.** `packaging/build_app.sh` (full: icon, freeze, verify, sign, DMG), exit 0.
- **Identity.** The record inside the app names commit `ffe2daa` in full, and its source digest
  equals the digest recomputed on the working tree as it was built (checked before the icon was
  restored). The three changes were found in the frozen archive inside the executable, read with
  `CArchiveReader`: `_instrument_header`'s header keys and the declared-unit note in
  `nanoscope.io.text`, the remedy sentence in `nanoscope.gui.workflow_status`, and all seven new
  methods plus the button's label in `nanoscope.gui.calibration_panel`.
- **Integrity.** `verify_bundle.py` passed inside the build; `codesign --verify --deep --strict`
  passes and the app satisfies its Designated Requirement; the signature is ad-hoc (not
  notarized); `hdiutil verify` reports the DMG checksum VALID.
- **Tests.** The full 906-file suite was **not** re-run for this build; it was last run in full
  for 49.45.53 (2026-12-03). What ran here, on the working tree as built: every test file that
  touches the three changed modules, found by grep, together with `tests/io` — 1,095 passed, 4
  skipped, one process, 6 min 50 s — under the Python and Qt the app ships, and the same files
  under the development Python (PySide6 6.11.1), in two runs of 746 and 388. The new files are
  `tests/io/test_instrument_header.py` (15), `tests/gui/test_calibration_apply_to_matching.py`
  (12) and `tests/gui/test_locked_sentence_names_the_remedy.py` (6); three existing files had
  pinned sentences updated deliberately, named in the commits.
- **A/B against the previous release.** `probe_path` and a first and last window were run over
  18 recordings and tables — two of the owner's ABFs (24 M and 45 M samples), plain trace CSVs,
  six event tables, two unrelated CSVs, a README, the stripped Xviewer copy and the Xviewer
  original — against this tree and against a `git archive` of `3069625`, the commit these three were built on top of. That baseline differs from 49.45.53's commit (`860aedf`) in no runtime code at all — `git diff 860aedf..3069625 -- nanoscope` is empty — so it is the released app's reader behaviour that was compared. Every line of
  both outputs is identical, window hashes included, except the Xviewer original, which 49.45.53
  refuses and this build opens: 915,230 samples at a declared 5,000 Hz, `t0` −205.5514 s, no
  issues. (The first attempt measured nothing: `python3 -I` ignores `PYTHONPATH`, so both halves
  imported the installed `nanoscope`. The run above sets `sys.path[0]` from the tree and asserts
  `nanoscope.__file__` lies inside it.)
- **Self-test.** `--self-test`: 23 of 23 checks passed from `dist/` and 23 of 23 again from
  `/Applications` after installing from the DMG. The ML and real-recording checks are skipped by
  design when no model or file is passed.

## Installation

`/Applications/NanoScope.app` was replaced with the app copied out of the DMG (attached
read-only); the copy's signature was verified before the old app was removed, and its
`_build_info.json` names the build ID above. The guide inside the installed app is identical to
`docs/USER_GUIDE.md` at the commit, and the DMG's `INSTALL.txt` to `packaging/INSTALL.txt`.

## GitHub release

`v51.40.60` was published on 2026-12-17 at 01:59:33 UTC, with its tag on `ffe2daa`, and is
marked Latest. It was made as a draft first: GitHub's SHA-256 and size of each of the three
uploaded files (`NanoScope-51.40.60-arm64.dmg`, `INSTALL.txt`, `SHA256SUMS.txt`) equalled the
local file's before it was published.

The notes say outright that the full suite was not re-run, and what was run instead.

## Windows ZIP

Publishing started GitHub's Windows workflow twice, on the release event (run 49955395599) and
on the tag's push (49955396938); only the release run attaches the ZIP. All three of its jobs
succeeded.

- **Tests.** 1,444 passed, none failed, 36 skipped, on `ffe2daa`: the 89 test files the Windows
  job covers (core, file I/O, packaging and recovery).
- **Build.** `NanoScope.exe` was built and passed its self-test (23 of 23 checks) on the Windows
  machine before it was zipped.
- **Upload.** `NanoScope-51.40.60-win64.zip` (570,710,370 bytes, SHA-256
  `fd9402f1e89ba01e72e9f386ed742015a125caf9850191832a2955066a29bd41`) was attached and its line
  added to the release's `SHA256SUMS.txt`. Both lines of the published file equal GitHub's own
  SHA-256 of the DMG and of the ZIP, and the Mac check in the release notes
  (`shasum -a 256 -c --ignore-missing SHA256SUMS.txt`) passes against the published file.
- **The release's own build number, for the first time.** The change made on 2026-12-03
  (`3069625`) was written so that a Windows build made for a release takes the release's number
  instead of the minute it was built, and this is the first real release to run that path. Read
  out of the published ZIP without downloading it: `bundle_version` **51.40.60** and
  `release_tag` **v51.40.60**, from a build made at 02:02 UTC — 62 minutes after the Mac app,
  which under the old behaviour would have shown 51.41.62 or thereabouts. 49.45.53's ZIP showed
  49.45.65 against a release numbered 49.45.53; this one agrees with its release.
- **Contents**, read from the ZIP's directory on GitHub over HTTP range requests:
  `NanoScope.exe` and `_internal/` at the top level, 2,505 entries, 1,638 MB unpacked. The build
  record inside names commit `ffe2daa` in full, a clean working tree and build ID
  `20261217T020238468907Z-ffe2daa70cf5-359266a3aeee`.
- **Source identity.** The ZIP's source digest is
  `359266a3aeee5b47e466da8ac3a4169a5c16f6de4c1cba9407822189207baa51`, which cannot equal the Mac
  app's: the digest follows the platform's line endings (eight packaging text files) and file
  order, and the Mac build's includes the regenerated icon. It was **not** reproduced on the Mac
  from a Windows-line-ending clone this time, as it was for 49.45.53.

The release was then retitled "NanoScope 51.40.60 — Apple Silicon and Windows", and its notes
were changed to name the ZIP as present and to state that its About window shows the release's
own number.

## Manual and guide

The illustrated manual was not rebuilt, at the owner's word on 2026-11-12: it is still edition
2026-11-11 and names build 46.31.52. The written guide that Help ▸ User guide… opens is
unchanged from 49.45.53: it does not describe the Xviewer header block, the remedy sentence or
**Apply to N matching…**; the `CHANGELOG.md` entries and the controls' own tooltips do.

## Not verified or not updated for this build

- The full test suite: not re-run (see **Tests**). The three changed modules and `tests/io` were
  covered; the rest of the suite rests on 49.45.53's run and on the unchanged source.
- `tests/gui/test_p0_integration.py::test_nothing_still_names_a_removed_control_or_the_old_button_text`
  fails on this machine, and did before this change: it walks git-ignored generated manuals
  (`docs/manual.html`, `docs/manual-markdown/manual.html`) and the untracked 2026-09-12 audit
  snapshot, which still name removed controls. Nothing tracked is implicated.
- The new features through the real GUI: the strip, the chip and the new button were driven in a
  headless `MainWindow` over three Xviewer recordings (the button read "Apply to 2 matching…",
  the status line "Applied to 2 other recording(s).", and all three recordings came out with a
  current channel and only CURATE locked), and the installed app opened the Xviewer original
  through its own self-test. Nobody has clicked the button in the app on screen.
- The bundle self-test's "real recording end to end" check cannot cover this format: it picks
  the detection channel by the file's declared kind, which for an Xviewer export is never
  `current`, so it ran on CH2 — the command voltage — and failed on "noise RMS is 0.0". The file
  itself opened, which is what that run shows.
- The Windows program in use: built, tested and self-tested on GitHub's Windows machine only.
  Nobody has run it by hand, and the ZIP was not downloaded or unpacked here.
- The SanDisk kits: the drive was not mounted.
- Notarization: not done (ad-hoc signature only; users click Open Anyway).
- Interactive use on the real display: the checks ran offscreen and through the self-test.
- The general `CI` workflow on GitHub: it has never started a job, because its file is invalid,
  so the red mark it leaves on this commit says nothing about the code. The Windows workflow is
  a separate file and does run.
