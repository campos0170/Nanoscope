# Release verification — 2026-12-18

Build **51.60.80** of NanoScope 0.1.0 for Apple Silicon, built from commit `2681004` on
`codex/beta-sweep-fixes` (pushed). It replaces build 51.40.60 (2026-12-17) in `/Applications`
and is published as GitHub release `v51.60.80`.

| Item | Value |
|---|---|
| Build ID | `20261218T104045606542Z-2681004d6d63-dirty-ff9b21d62dbd` |
| Built | 2026-12-18 10:40:45 UTC (preflight stamp; the build log closed at 10:43:53 UTC) |
| Source SHA-256 | `ff9b21d62dbd3595cd398886164537cb142eba003aada9683fa7fb29a572938f` |
| Executable SHA-256 | `14b2f78dec121433fc56b635859a3290df9ff69f03135df6ef94c5058cb0e09a` |
| `dirty` | the application icon, which every build regenerates; restored afterwards, no source file differed from the commit |

An earlier build of the same morning, **51.58.2** from `14d8aa2`, was installed and then
superseded before any release was published: `2681004` fixes ten red tests that 51.58.2 shipped
with, and the owner chose to rebuild rather than publish. That build is not kept — no DMG, no app,
no rollback copy — and its own build log records the same in-build verification steps as this one
but names no version, commit or build ID, so **51.58.2's identity is recorded only here and in
this session's history**. Nothing below rests on it.

## What is new since 51.40.60

Two commits, each with its `CHANGELOG.md` entry (a third, `bb32ba8`, is the previous release's
own record and changes no code).

- **What Edit ▸ Undo can reach (`14d8aa2`).** Five paths that destroyed work with nothing to
  press became steps. A detection run is undoable *including the first one* — the undo history
  held versions of an event table and structurally could not hold its absence, so the history
  now takes a run and the settings that produced it back together, and a new
  **Analysis ▸ Discard this detection table…** asks for the empty table deliberately. A deleted
  saved figure comes back whole: ids, snapshot, data and provenance bytes, each in its own place
  in the project. Every write to the saved library (save, overwrite, rename, delete, import) is
  a named step. A project source's name and colour are undoable across both registries at once.
  Plot templates and appearance presets gained an **Undo delete** button rather than an Edit-menu
  step, because ⌘Z inside a plot window already means that plot's own history. **Nine** dialogs
  that ended "This cannot be undone" now name what takes the write back — five in `panels.py`,
  one in `plot_templates.py`, three in `plots_panel.py` — and **four** more say so where they
  said nothing: the Analysis Explorer's *Delete figures?*, `plot_templates.py`'s *Delete
  template*, and the two saved-appearance questions that share `_ask_preset`. The Edit menu also
  changed where the history drops its oldest step to stay inside its memory ceiling: a new
  `_ceiling_note` names whose history was shortened, and the label carries that loss even when
  there is a step to press — which is a production change, not only wording. No dialog in the
  application still ends with that sentence. The phrase survives eight times in the source: three
  undo-history ceiling notices, each written twice for the singular and the plural, where it is
  true, and two code comments quoting the old wording.

  Three numbers for this have been written down and only one of them is right. The commit message
  of `14d8aa2` says eleven dialogs said "This cannot be undone"; nine did. `CHANGELOG.md` says
  "the four dialogs", which is correct but scoped: it counts only the saved-protocol and
  model-preset confirmations that paragraph is about. An earlier count of six, made for this
  record, missed the three dialogs whose sentence wraps across two source lines
  (`panels.py` 3428, `panels.py` 6120 and `plots_panel.py` 6557 at `bb32ba8`), which a search
  for the whole phrase on one line cannot see.
- **A bootstrap the Plots window could not finish (`2681004`).** With **exponential + gamma
  (bimodal)** on screen, the window asked its advisory worker for a 200-replicate bootstrap of
  that family. The `n_boot=200` argument stood at both of the window's call sites, but only one
  of them ever ran: the other is the `_refit` rung at `plots_fit_mixin.py:433`, which
  `_better_component_count` reaches only for the families in `_MULTI_COMPONENT_FITS`, and this
  one is not among them. The commit fixed that second site as a latent trap for whichever family
  is added to that tuple next, not as a second live request. One replicate of this family is a full twelve-start
  Nelder–Mead — the whole point fit, not a resample of a finished one — so on the −600 mV merged
  dwell table in the regression tests (n = 240, point fit 0.42–0.56 s) those replicates are
  85–112 s of processor time, against the 975–1634 ms the peaked families' deferred bootstrap
  costs. Those four timings were measured once, by the commit, and are not re-measured here (see
  **Not verified**); the structure around them — two call sites, the twelve-start Nelder–Mead in
  `stats.py`, each replicate re-entering the whole point fit, n = 240, the note key carrying the
  sample digest, the seam left wired — is in the code and was read there. It also could never land: the deferred note's key carries the sample digest, so every
  curation click asked for a bootstrap of a different sample and superseded the one running,
  while Details kept promising "they appear when you stop clicking". The window now asks for the
  point fit alone. `stats.fit_dwell_exp_gamma`'s own `n_boot` is untouched and still tested with
  bands and persistence; the `deferred_ci` seam is left wired, so any future control can only
  ever get a deferred bootstrap. The user-visible consequence is deliberate: this family now
  reports **no confidence interval**, instead of promising one it never delivers.

  The ten red tests `2681004` clears had **two** unrelated causes, both landing on `8661d35`.
  Eight came from the bootstrap request above, and two have nothing to do with it: `8661d35` also
  replaced the Plots window's three-item **Time unit** combo with a single fixed, disabled "ms",
  so `set_time_unit("s")` now raises *unknown time unit 's'; this window offers ['ms']*. The two
  tests driving that control were rewritten around the contract the window actually has — one
  reads the unit off the window instead of hardwiring it, the other is an explicit tripwire that
  fails the day a second unit is offered and names the body to restore from git history. No test
  was deleted.

The second commit reverses `test_exponential_gamma_point_worker_defers_200_bootstrap_replicates`,
which `8661d35` added to pin the 200-replicate request. Both contracts could not hold; the test
is renamed, reversed, and carries the whole reason in its docstring.

## Outputs

| File | Size | SHA-256 |
|---|---|---|
| `dist/NanoScope-0.1.0-arm64.dmg` | 426,561,990 bytes | `6c4c2d7f65a8042714ba0de41f40c5d30757a42c5739851b1f0a2caf224e0831` |
| `dist/NanoScope.app` | 1.4 GB | executable as above |

No earlier build was kept, as the owner asked on 2026-11-11: `dist/` was emptied before this
build and the installed app was replaced directly, so there is no local rollback copy.

## Build and checks

- **Environment.** The same private, no-download environment as the 2026-12-17 build, with the
  PySide6 6.9.3 overlay on `PYTHONPATH`: `build_identity.py --check-environment` reported 76
  packages and no compatibility issues (Python 3.11.7, PyInstaller 6.21.0). The build record
  names `pyside6 6.9.3` / `shiboken6 6.9.3`, not the environment's own 6.11.1.
- **Command.** `packaging/build_app.sh` (full: icon, freeze, verify, sign, DMG), exit 0, from a
  clean tree with `dist/` emptied first.
- **Identity.** The record inside the app names commit `2681004d6d6350328684b06baf746df938ac26e5`
  in full, and its source digest equals the digest recomputed on the working tree as it was built
  (checked before the icon was restored).
- **The changes are in the shipped bundle.** Read back out of the frozen executable's embedded
  archive with `CArchiveReader`, three ways:
  - eleven strings that the undo work introduces are present. Seven were searched for first —
    `_place_birth_with_its_own_form`, `_run_table_can`, `Discard this detection table`,
    `_forgot_with_table`, `All eight destructive writes`, `Nothing was put back`,
    `saved_figures` — in `nanoscope.core.history`, `nanoscope.gui.main_window` and
    `nanoscope.gui.plot_appearance`. Three more strings were searched for in the same pass and
    found, but they prove nothing on their own and are not counted here: `clear_redo` (12
    occurrences in those files before this change), `drop_redo_reached` (2) and `its event table
    is no longer on screen` (1) all pre-date it, and their counts merely rose. A first pass named
    `nanoscope.gui.panels` among the modules covered when in fact none of those strings occurs in
    it, in the bundle or in the source, leaving its 106 changed lines unchecked; the check was
    extended with four strings that are new to that module — `Edit ▸ Undo takes it back.`,
    `Edit ▸ Undo puts the chain back.`, `Edit ▸ Undo takes the deletion` and the
    `libraryWritten` signal — and all four are in the bundle;
  - the shipped `nanoscope.gui.plots_fit_mixin` code object matches `compile()` of the committed
    source on every field a code object carries except the two that record where it was read
    from — name, argument counts, flags, bytecode, names, varnames, free and cell variables and
    constants, nested code objects included, zero differences. This is the right check for this
    fix and a limited one: what the fix changes is two constants, and its bulk is comments, which
    never reach a code object. So the comparison proves the shipped bytecode and constants are
    those of the committed source, and would pass equally for a source whose comments differed.
    String markers could not have shown even that much, since the fix adds no new string;
  - no function in the frozen module that names `fit_dwell_exp_gamma` or `n_boot` still carries
    the constant `200`.
- **Integrity.** `verify_bundle.py` passed inside the build; `codesign --verify --deep --strict`
  passes and the app satisfies its Designated Requirement; the signature is ad-hoc (not
  notarized); `hdiutil verify` reports the DMG checksum VALID.
- **Self-test.** `--self-test`: 23 of 23 checks passed from `dist/` and 23 of 23 again from
  `/Applications` after installing from the DMG. The ML and real-recording checks are skipped by
  design when no model or file is passed. The runs at build time printed to a terminal and left no
  artifact, so both were run again for this record against the same two bundles, 23 of 23 each, and
  that output was kept.

## Tests

The repository holds 977 test files at this commit. The full suite was **not** re-run for this
build; it was last run in full for 49.45.53 (2026-12-03), which covered 906 of the 969 files that
existed then. The other 63 are left out by the runner because they contain the maintainer's own
absolute path; that is an exclusion rule, not a refusal to run — most of such a file runs fine
elsewhere and only its own path-guard test fails — and the rule still applies.

What ran, and when, because not all of it ran on the tree that was built:

- **Under the Python and Qt the app ships** (PySide6 6.9.3), one file per pytest process, on the
  tree as built: the 18 files covering the undo work — **437 passed, none failed** — and the 4
  files covering the Plots fix — **76 passed, none failed**. Two disjoint sets: 22 files, 513
  tests. This matters more than usual here, because almost all of `14d8aa2` is Qt surface: menus,
  dialogs and button rows.
- **Under the development Python** (PySide6 6.11.1), on the tree as built: the four Plots-fix
  files one file per process — **76 passed** (22 + 25 + 12 + 17) — and, re-run for this record,
  every undo-area file the sweep below had shown red together with the eight suites written or
  rewritten for this release, 13 files one per process: **216 passed, none failed**
  (22, 15, 12, 9, 10, 22, 25, 40, 22, 8, 10, 5, 16). The eight suites alone are the first eight
  of those and come to 155, which is the figure an earlier run recorded at 00:29:53 — 24 seconds
  before `14d8aa2` was committed. That earlier run left a log with no file list in it, so the
  re-run above is what this record stands on.
- **A 224-file sweep**, chosen for every area `14d8aa2` touches, run on 2026-12-17 from 22:33 to
  22:59 — **on the uncommitted work-in-progress tree**, hours before `14d8aa2` (00:30) or
  `2681004` (01:23) existed. It was not one file per process: `run-suite.sh` batches 40 files
  into each pytest run, so the 224 files went through six processes (40/40/40/40/40/24). What it
  recorded:
  - chunk 1: 1,058 passed; chunk 6: 366 passed.
  - chunks 2 and 5: 14 failures in 5 files, all in the undo area and all work-in-progress reds in
    files the finished commit then fixed — every one of those files is in the 13-file re-run
    above and is green.
  - chunks 3 and 4 both died with exit 139 and no summary. Their 80 files were re-run one per
    process at 00:00, which gave **11 failures in four files** and one further segfault.
  - Of those 11, ten are in `test_rk_budget_and_units_panel.py`,
    `test_rp_one_pane_one_unit_panel.py` and `test_fup_cancel_poll_panel.py` — the ten that
    `2681004` clears. All three files are green at the built commit under both Pythons.

    How much of that is the code and how much is the tests was measured rather than argued, since
    `2681004` edits both. A copy of `14d8aa2` was taken, its `nanoscope/gui/plots_fit_mixin.py`
    replaced with `2681004`'s and nothing else touched — the new production code with the **old**
    tests — and the three files were run there against their own `NANOSCOPE_EXPECT_ROOT`:

    | file | red before | red with the production change alone |
    |---|---|---|
    | `test_rk_budget_and_units_panel.py` | 5 | 1 |
    | `test_rp_one_pane_one_unit_panel.py` | 3 | 2 |
    | `test_fup_cancel_poll_panel.py` | 2 | 1 |

    So **six of the ten are repaired by the production change**, and four needed their own
    expectations updated: the two `rp` tests of the Time-unit combo `8661d35` removed, and two
    that quoted the fitter's old sentence about this family
    (`test_the_pane_says_the_fit_is_coming_and_then_shows_it` and
    `test_a_family_that_offers_no_interval_stays_silent`). That is a different split from the
    commit message's eight-and-two, which counts *causes* — eight reds caused by the bootstrap
    request, two by the removed combo. Both are true of different questions, and the record needs
    both: a reader asking "what did the shipped code actually fix?" gets six.
  - The eleventh is `test_s3_dl_history_scope.py`, a menu-wording control test genuinely
    invalidated by the undo work: a first run is now a step, so the menu no longer reads "nothing
    to undo on this event table". It was rewritten in `14d8aa2` to pin the real contract, with
    the reason in its docstring. Two of the chunk-2 and chunk-5 failures were the undo work too —
    `test_s5_persistence_undo_depth_disclosure.py::test_the_menu_at_the_undo_floor_names_the_depth_ceiling`
    and a sibling in `test_s6_plots_undo_depth_disclosure.py` — and they are what the new
    `_ceiling_note` answers: the Edit menu now carries the ceiling's loss even when there is a
    step to press.
  - `test_lay2_detection_actions_above_the_fold.py` exited 139 **while running alone in its own
    process**, after 22 of its 28 tests, inside
    `test_response_design_has_a_visible_door_and_…` where it builds a `MainWindow`. Re-run alone
    it is **28 passed**. It was in one of the two chunks that died, so the chunked run says
    nothing about it either way. This is an intermittent crash reproduced once, not a casualty of
    parallel load — nothing ran in parallel with it.
- The three fit/pane files had never been part of any green baseline. All three default
  `NANOSCOPE_EXPECT_ROOT` to the maintainer's own path, which is the only reason they sit in the
  63-file excluded set — not because they open a recording — so no clean-clone sweep had ever
  executed them, and nobody saw these ten go red when `8661d35` landed.

## Installation

`/Applications/NanoScope.app` was replaced with the app copied out of the DMG (attached
read-only); the copy's signature was verified and its build record read before the old app was
removed, and both name build 51.60.80 and commit `2681004`. The guide inside the installed app is
identical to `docs/USER_GUIDE.md` at the commit (`6723a056…`), and the DMG's `INSTALL.txt` to
`packaging/INSTALL.txt` (`cc8741e2…`). The executable inside the DMG has the same SHA-256 as the
one in `dist/`.

## GitHub release

`v51.60.80` was published on 2026-12-18 at 15:44:47 UTC, with its tag on
`2681004d6d6350328684b06baf746df938ac26e5`, and is marked Latest. It was made as a draft first:
GitHub's SHA-256 and size of each of the three uploaded files equalled the local file's, checked
twice before publishing. The draft was edited onto this build rather than recreated, which is this
session's own record and not something GitHub's data can show — a recreated draft would carry the
same `created_at` and `updated_at`.

One of those three files has since changed on the release and no longer matches the staged copy
the draft check used: GitHub's Windows job replaced `SHA256SUMS.txt` with a two-line version (190
bytes, `d45cda2f…`) when it attached the ZIP. Both of its lines were checked against GitHub's own
digests of the DMG and the ZIP after the fact, and both agree.

The notes say outright that the full suite was not re-run, and what was run instead. They also
state the one consequence a user meets: exponential + gamma now shows no confidence interval.

Once the Windows ZIP was attached the release was retitled "NanoScope 51.60.80 — Apple Silicon
and Windows" and its notes were changed to name the ZIP as present, with its test and self-test
results and its build number. The same edit corrected one sentence that was wrong when published:
the notes had called the repository's suite "906 test files", which is the count a clean clone
could run at 49.45.53, not the number of test files the repository holds.

## Windows ZIP

Publishing started GitHub's Windows workflow twice, on the release event (run 50329966599) and on
the tag's push (50329968540); both succeeded, and only the release run attaches the ZIP. All three
of its jobs passed.

- **Tests.** 1,444 passed, 0 failed, 0 errors, 36 skipped, on `2681004`: the test files the
  Windows job covers (core, file I/O, packaging and recovery). The totals equal 51.40.60's
  exactly because neither commit adds or removes a test the Windows job runs — every new test
  file in this release is under `tests/gui`, which that job does not cover. It does cover
  `tests/core`, and `14d8aa2` changed `nanoscope/core/history.py`, so this is a pass over changed
  code, not a pass over untouched code.
- **Build.** `NanoScope.exe` was built and passed the same in-bundle self-test the Mac app runs
  (23 of 23 checks) on the Windows machine before it was zipped.
- **Upload.** `NanoScope-51.60.80-win64.zip` (570,747,733 bytes, SHA-256
  `3f58d9775995aa4129bd07faed50a78dedfb93ba37e2de7038dea8715f7ce1b3`) was attached and its line
  added to the release's `SHA256SUMS.txt`. Both lines of the published file equal GitHub's own
  SHA-256 of the DMG and of the ZIP.
- **The release's own build number, a second time.** `3069625` (2026-12-03) made a Windows build
  for a release take the release's number instead of the minute it was built; 51.40.60 was the
  first release to exercise it and this is the second. Read out of the published ZIP without
  downloading it: `bundle_version` **51.60.80** and `release_tag` **v51.60.80**, from a build made
  at 15:48:06 UTC — under the old behaviour that minute would have read 51.63.88, five hours after
  the Mac app's 51.60.80.
- **Contents**, read from the ZIP's directory over HTTP range requests: `NanoScope.exe` and
  `_internal/` at the top level, 2,505 entries, 1,638 MB unpacked. The build record inside names
  commit `2681004d6d6350328684b06baf746df938ac26e5` in full, a clean working tree and build ID
  `20261218T154806207309Z-2681004d6d63-34c029792cf7`.
- **Source identity.** The ZIP's source digest is
  `34c029792cf7509568bbf68928494a207cfed8cc3d745c3760db1e0f681fc7ae`, which cannot equal the Mac
  app's: the digest follows the platform's line endings and file order, and the Mac build's
  includes the regenerated icon. It was **not** reproduced on the Mac from a Windows-line-ending
  clone, as it was for 49.45.53.

## Manual and guide

`docs/USER_GUIDE.md` was updated with the undo work (57 lines added in `14d8aa2`): §9b now says
which writes are steps and §10 covers saved figures, and the guide inside the installed app is
byte-identical to the repository's. It says nothing about the Plots-window change — `2681004`
updated `CHANGELOG.md` only — so the fact that exponential + gamma now reports no confidence
interval is recorded in the changelog and in the fitter's own printed sentence, not in the guide.

The illustrated manual was not rebuilt, at the owner's word on 2026-11-12: it is still edition
2026-11-11 and names build 46.31.52.

## Not verified or not updated for this build

- **No A/B against the previous release.** 51.40.60's record compared reader output over 18
  recordings and tables against the released app, because that release changed how a file is read.
  Nothing in this release touches reading, detection, measurement or export: `git diff
  ffe2daa..2681004 -- nanoscope/io nanoscope/analysis` is empty. An A/B of that kind would have
  compared two identical readers, so none was run.
- The full test suite: not re-run (see **Tests**). What ran covered the changed modules and the
  areas around them; the rest rests on 49.45.53's full run and on unchanged source.
- The 63 test files that name the maintainer's own path still do, as of this release. The three
  fixed in `2681004` pass **in this checkout**; they would still fail from a clean clone, for the
  path reason rather than the bugs. Nothing in this release changes that. (Two corrections,
  2026-12-18, after this release: "the 63 test files that pin `NANOSCOPE_EXPECT_ROOT`" was loose
  — only 11 files use that variable; 63 was the count of files containing the bare path string.
  And the claim no longer holds on `codex/beta-sweep-fixes`: eight of the 63 named the path for a
  reason unrelated to the maintainer's data and were converted to derive the root from the test
  file's own location, the three fit/pane files among them. The count is now 55, and those three
  were measured passing from a tree copied outside the home directory.)
- Nobody has clicked any of this in the application on screen. The undo steps, the new
  **Discard this detection table…** command, the **Undo delete** buttons and the Plots window's
  fitted families were exercised headlessly, through tests and the bundle self-test only.
- The exponential + gamma change was not driven by hand against one of the owner's recordings; its
  evidence is the regression tests and the measurements recorded in `2681004`.
- The timing figures quoted for that family (0.42–0.56 s per point fit, 85–112 s per 200
  replicates, 975–1634 ms for the peaked families) are measurements taken once, on one table, and
  recorded in the commit message. They were not re-measured for this build.
- The Windows program in use: built, tested and self-tested on GitHub's Windows machine only.
  Nobody has run it by hand, and the ZIP was not downloaded or unpacked here — only its central
  directory and build record were read over HTTP.
- The SanDisk update kits: not touched. They still carry 49.45.53.
- Notarization: not done (ad-hoc signature only; users click Open Anyway).
- The general `CI` workflow on GitHub: it still has never started a job, so the red mark it
  leaves on this commit says nothing about the code. The Windows workflow is a separate file
  and does run. (Corrected 2026-12-18: this entry first said the file is invalid. It is not —
  `.github/workflows/ci.yml` parses as valid YAML with three well-formed jobs, no duplicate
  keys, no tabs and no BOM. Why GitHub never starts it has not been established from the file;
  it needs to be read off GitHub's own workflow-validation message.)
