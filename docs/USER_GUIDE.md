# NanoScope — User Guide

A specialist walkthrough from opening a recording to exporting a curated event population.
Edition 2026-11-05: plotting and analysis controls checked against installed NanoScope build **45.37.98**.
Build ID: `20261105T043813486839Z-nogit-5447ddda145a`. The new control illustrations
use synthetic validation fixtures; historical apo-ferritin results retain their dates.
The persistent study library and unified incubation/curation workflow retain their
2026-09-29 review of build `40.16.59` (workflow introduced in `40.15.59`).
Other main-analysis chapters retain their 2026-09-11 review against source `703a96a`,
unless a later date is stated. The illustrated manual, HTML, PDF and control reference
are maintained with this guide. Older illustrations and historical results have not
all been recaptured or rerun; they are not current benchmark or calibration guarantees.

For click-by-click plotting instructions, start with the [illustrated manual](manual.html):
**Analysis and plotting: navigation guide**, then **Your first plot: a worked histogram**.
Continue with **Current population plots: recipes and interpretation** for the individual
analysis recipes, and the analysis troubleshooting guidance when a control, source or result
does not match what you expect. The sections below provide the companion reference.

If you know the open-pore current or can identify open-pore intervals, see
[Recording-specific open-pore references](OPEN_PORE_REFERENCE.md). This optional
workflow accepts your evidence for one recording/channel, previews candidate events
without replacing the table, and requires deliberate fresh detection to apply it.
The Automatic workflow below remains available and unchanged.

For the 2026-09-12 source update, see [Measurement-quality and acquisition-bandwidth
advisories](MEASUREMENT_RELIABILITY.md): how to inspect baseline/polarity warnings in
the Results panel's Summary tab, enter acquisition metadata on the Recording tab, and distinguish unassessed
hardware resolution from the existing software-filter flag. The detailed addendum
remains a separate companion document; this incubation-focused edition does not
claim a new audit of all measurement-advisory behavior.

> ## Before your first detection — establish the reference
>
> Every depth in this app is measured against an **open-pore baseline**, and the window that
> estimates it is a property of **your pore**, not of the app. Across four reference recordings on
> this bench the right window ranges from **0.03 s** (a gating pore) to **2.0 s** (a pore with a
> 521 ms partial clog) — a factor of 67. The app ships a default of **0.5 s / 0.1 s**, and on the
> gating pore that default is **3.3× worse than the estimator it replaced, with every health check
> reading `ok`.**
>
> For the Automatic estimator: open **Preprocess workspace → Event reference**, press **"Estimate window settings"**, and inspect the proposal before
> deciding whether it is appropriate. Only then press **"Use proposed windows"** if you want to apply it,
> and inspect the updated overlay afterwards. The existing overlay before applying the proposal does
> not show that proposal's baseline. Measurement usually takes a few seconds — measured 2 s on a 3 M-sample recording
> and 6 s on 9 M samples — and the button reads "Measuring…" while it runs, so a two-second wait is the
> click landing, not the click failing. §5a explains what the two windows mean and how to read the
> proposal.
>
> Alternatively, use an independently known signed open-pore current or identified open-pore
> intervals through the recording-specific workflow above. These are explicit user assertions,
> not automatically verified truth. No health score alone establishes which plateau is open pore.

## Contents

1. [The workspace](#1-the-workspace)
2. [Loading recordings](#2-loading-recordings)
3. [Calibration](#3-calibration)
4. [Viewing the trace](#4-viewing-the-trace)
5. [Filtering](#5-filtering)
5a. [The open-pore baseline — **measure this recording**](#5a-the-open-pore-baseline--measure-this-recording)
6. [Event detection](#6-event-detection)
7. [The event table & characterization](#7-the-event-table--characterization)
8. [Manual measurement](#8-manual-measurement)
9. [The event inspector](#9-the-event-inspector)
9a. [When the open-pore baseline changes](#9a-when-the-open-pore-baseline-changes)
9b. [Undoing a change](#9b-undoing-a-change)
9c. [Reconciling detectors & building training labels](#9c-reconciling-detectors--building-training-labels)
10. [Population plots & machine learning](#10-population-plots--machine-learning)
11. [Noise spectra (PSD)](#11-noise-spectra-psd)
11a. [Reopening a project](#11a-reopening-a-project)
11b. [Recovering unsaved work after a crash](#11b-recovering-unsaved-work-after-a-crash)
11c. [Complete analytical projects — Stage 3](#11c-complete-analytical-projects--stage-3)
12. [Exporting](#12-exporting)
13. [Keyboard shortcuts](#13-keyboard-shortcuts)
14. [Known limitations & caveats](#14-known-limitations--caveats)

---

## 1. The workspace

The main window has four regions:

- **Left dock — Recordings.** A tree of open recordings grouped by applied voltage. Each recording
  expands into its channels; a checkbox next to each channel toggles it in the viewer, and a colour
  swatch sets its trace colour. Dead channels are greyed out.
- **Centre — the workflow strip** (`Open › Calibrate › Preprocess › Detect › Curate › Analyze`, showing
  where you are), then the **analysis launcher** row, then **the trace view** with a **navigator**
  strip beneath it (a full-extent overview with a draggable region box).
- **Right dock — Inspector**, one row of tabs in the order the work is done: **Recording** (what the
  file holds, and its calibration), **Signal** (the filters and the open-pore baseline), **Detect**
  (choose a detector, set it, run it) and **Manual** (add events by hand). The line above the tabs
  names the channel detection runs on.
- **Bottom dock — Results**, under the trace: a toolbar (the **Table** selector, **Columns…**,
  **Merge…**, the table's constant columns such as `recording = …`, and the advisories link), a
  one-line status (the event count, or the amber stale
  notice), then **Events** / **Summary** / **Fits** / **Detector score**. Close it (its ✕,
  **View ▸ Panels ▸ Results**, or **⇧⌘R**) to give the trace its full height — nothing in it is
  lost; drag its top edge for more rows. It floats or docks on any side, and its place and height
  are remembered.
  **Columns…** opens a list of the table's columns in the order and wording of the header. Tick or
  untick as many as you like in one go: a click anywhere on a row toggles it, and Space and the arrow
  keys work too. The list stays open until you press Esc or click elsewhere. From 12 columns up, a
  filter box finds a column by its header or its name. **Show all**, **Hide all** and **Default
  columns** act on the whole list, or only on the filtered rows (*Show these* / *Hide these*) while
  a filter is active. **Default order** puts the columns back in the scientific order without
  changing which ones are shown. The table always keeps at least one column: Hide all leaves
  **accepted** visible. Right-click a column header for **Hide “column”** and **Columns…**. Drag
  headers to reorder. The view is remembered, and it is one view for every table the selector
  shows: what you chose for a column one table lacks (amplitude columns before Curate ▸ Apply, ML or
  hand-made columns) is kept for when it is back. **Default columns** resets those too.

**Two rules for changes.** Settings take effect when you press the panel's run button: **Apply**
in the Recording tab, **Detect** in the Detect tab, **Update plot** in the Analysis Explorer. A **●** on
that button (**Apply ●**, **Detect ●**; Update plot shows a count) means there are edits it has not
run yet, and **Ctrl/⌘+Return** presses it from the field you are typing in. Curation (accept,
reject and labels in the event table, the Event inspector and the Event gallery) takes effect at
once, and **Edit ▸ Undo** takes it back.

The **analysis launcher** starts with **Analysis home**, followed by shortcuts to
**Distributions**, **Event waveforms**, **Noise spectrum**, **I-V / conductance**,
**Voltage dependence**, **Report figures** and **Event gallery**. Full tool names match the
menus and Explorer pages. When space is limited the buttons show short names (Distributions,
Waveforms, Noise, I-V, Voltage, Report, Gallery), never a symbol alone; hover to see the full
name. On a Mac all seven fit when the window has the size NanoScope opens at (1440 × 880)
with both side panels shown. Where they do not all fit, the last buttons move into a **More**
menu at the end of the row, listed by their full names. A shortcut
you cannot use yet stays on the row, greyed (under More it reads *(unavailable)*);
hover it to read what the surface does and why it is not available, or click it to have the reason
posted in the status bar. Each button opens exactly what the matching menu command does.
The interactive surfaces share **Analysis Explorer**. Its **Figures** list contains independent
live figures of all eight types: Distributions, Distribution summaries, Comparison figures, Event
waveforms, Noise spectrum, I-V / conductance, Voltage dependence and Subpopulations. Several figures
of one type can coexist. Snapshots and compositions are frozen entries in separate groups.
The toolbar provides **Figures**, **New ▾**, **Duplicate**, **Undo**, **Redo**, **Update plot ▾**, the pinned
**Style ▾** name, **Export ▾**, and the inspector toggle; **Reset figure** lives in Update plot's
menu. **Data & analysis** changes the selected figure's recipe; **Format** edits its presentation.

Choose a named figure to open it. A **Dormant** row retains its record without a loaded editor;
**Current**, **Stale**, **Saved result** and **No data** describe saved-result freshness. The
live header says **SAVED RESULT** for a retained editable result; frozen **Snapshots** remain separate. New states input requirements
and creates an empty figure. It does not calculate a result. Duplicate retains the selected live
figure's sources, pending/applied settings, result, words and appearance for an independent variant.
Rename changes the list name, not the plot title. Delete removes selected live or saved entries;
Restore deleted restores live figures during this project session. A selected Snapshot or composition
opens in the Explorer canvas with live Update/Undo/Style actions disabled; its exports use its saved data.
The header reports the figure's sources and result state. Noise and Event waveforms keep their own
Sources choices. With **Follow selection** on, changing the main selection stages the new source
and preserves the displayed result and analytical drafts until **Update plot**. Turning it off pins
that staged source. A pinned Event waveforms figure stays pinned to its detection run through accept,
reject, flag and label: **Update plot** draws the curated table. A new detection run is refused;
tick **Follow selection** and press **Update plot** to move the figure to it. A never-plotted
figure stays **No data** on reopening.

**New ▾ > From recipe…** carries the saved analytical settings and look, without sources or
computed results. Its **Include typed title, axis labels, fit wording and captions** option starts
off. Save and manage recipes in **Export ▾**. Distributions, summaries, comparisons, events, noise
and voltage dependence support recipes. I-V and Subpopulations explain why they have no separate
plotting recipe; Style, Duplicate and the report's analysis controls remain available.

The current project format is **v13**. v11/v12 files open with their saved native fields and frozen
compatibility defaults. Converting an older file offers Save and convert / Save a copy / Cancel,
retains a verified original backup, and verifies the staged workspace before replacement. Older
NanoScope builds cannot open v13. Raw recordings remain referenced files: keep them accessible.
Unknown/unsupported records and unavailable-source state remain identified and preserved.

### Current plotting controls: choose, update, inspect, export

The **Figures** toolbar toggle shows or hides the project list; **Ctrl/⌘Shift+L**
does the same. Hiding the list gives the canvas more space and does not delete figures
or recompute their data. The preference is remembered. The separate **Inspector**
toggle controls the right-hand panel. In a narrow window, scroll the inspector to reach
later groups and use the Figures toggle to make room for a pair matrix.

1. Use **New ▾ > Pair-plot matrix**, **Faceted comparisons** or **Individual-event
   overlays** for a direct comparison entry. Select the required **Sources**, then
   choose the columns and other settings in **Data & analysis > Plot**. A pair matrix
   compares several selected features in one figure; it does not require one manually
   created scatter plot per pair.
2. Press **Update plot** to apply a pending analytical change. A pending count or stale
   state means that the displayed result still belongs to the last completed recipe.
   Distributions also has immediate geometry redraws, including bins, normalization
   and log axes; inspect the pending indicator rather than assuming every control waits.
   Changing inspector tabs does not apply the draft. **Ctrl/⌘Return** commits the field
   being edited and requests Update. If an update fails, the previous result remains
   visible; the pending/stale state is retained. Correct the input and update again.
3. Use **Format** for appearance, and **Style ▾** for a reusable look. These controls
   act on the completed figure's presentation. **Undo** and **Redo** restore supported
   appearance changes without substituting an earlier measurement quantity or rerunning
   the analysis. **Reset view** restores the plot viewport; **Reset figure** in
   **Update plot ▾** resets the figure's appearance. They serve different purposes.
4. Inspect the figure header, source names and result state before **Export ▾**.
   Export uses the available completed result; it does not silently calculate a pending
   recipe. A frozen Snapshot or composition has its own saved data and disables live
   Update/Undo/Style actions. Select the intended live figure to resume analysis.

### Subpopulations: source identity and Generate UMAP

In a hosted Subpopulations figure, open **Data & analysis > Sources** and read the
recording, channel and detector before running an update. A report is pinned to its
original detection. Selecting another recording in the main window does not retarget
that existing report. For a new report, **Update plot** uses the selected detection
and the app's model-search defaults. For a bound report, it recomputes from the current
accepted events of the original detection with those defaults; it does not open an
analysis-settings dialog. Presentation controls in **View** do not rerun feature
extraction, PCA or mixture analysis.

If you curate events in the original detection, inspect the curation notice and press
**Update plot** when ready to replace the report. Until then, its numbers and exports
describe the completed analysis. If its source is missing, replaced or no longer
matches its scientific provenance, the update is refused and the saved report remains
intact. Select and restore the original source rather than relying on the current
selection as a substitute. **Event gallery…** and **Colour the trace** also require
the original, valid detection to be selected; reopening a report does not silently
apply its assignments to another recording.

To add UMAP to a completed report:

1. Open **Data & analysis > View** and press **Generate UMAP**.
2. Wait for the background calculation to finish. It uses that report's stored PCA
   scores, preserving its existing t-SNE coordinates, classes and mixture results.
   The view switches to UMAP when it succeeds. The button is unavailable while busy,
   when there are no suitable stored PCA scores, or when UMAP already exists.
3. Use **Embedding** to switch among the available captured embeddings, and
   **Colour by** to choose the grouping. These are presentation choices.
4. Save the project to retain the generated coordinates. Reopening shows the saved
   embedding without recalculation. **Report > Export report and tables…** exports
   the report; **Copy report** copies its text. A stored report without a valid live
   detection can still be viewed/exported and can generate UMAP from stored PCA scores.

UMAP and t-SNE are exploratory embeddings. Their neighborhoods, apparent clusters and
colors do not establish molecular identity; library versions can change coordinates.
**Full details** expands the explanatory report. On a small window, scroll its content
and the inspector to reach the remaining text and controls.

### Noise summary and fitting context

In **Noise spectrum**, inspect the source, **Signal** (raw or processed, §11), range and
estimator, then press **Update plot** to commit analytical changes. The 1/f exponent **α**, fit **R²** and
**descriptive fit only** qualification remain visible when **Full details** is
collapsed. Open Full details for the complete report. A descriptive slope is not a
calibrated test of a physical noise model. Keep the same calibration, bandwidth,
quiet-segment rule and estimator when comparing recordings. Standalone legacy Noise
windows label their local run control **Analyze / refresh**.

### Time presentation and stored units

Declared durations and clocks display **ms** in controls, axes, Results/measurement tables,
readouts, Study and report figures. The one exception is **incubation time**: it is stored, shown
and typed in **hours** (2 h reads `2`, never `7200000`) in the Incubation study tables and forms and
on the study figures. Friendly labels keep stable scientific column keys. A stored
`dwell_s=0.01` appears as `Dwell (ms)=10`; ms-labelled inputs convert back to seconds. A clock still
has an origin: instrument time and time from the first loaded sample must not be interchanged.
Unknown-rate data remains in samples; normalized time is dimensionless. Frequency/rates and charge
retain their own units. For a density, inverse unit factors keep the integrated probability
unchanged. Counts, probabilities and normalized violin width are not densities.

Raw tables, fitted scientific parameters, sample indices and established CSV keys keep their
canonical basis. Display columns, when exported, are separately named with quantity metadata.
Historical s/µs figures, saved pins and sampled curves receive a versioned presentation conversion
once, without rerunning analysis; literal custom wording remains literal. Review a typed unit label
when reopening it. Earlier prose below may state stored scientific windows in seconds; enter their
ms equivalents in current ms-labelled widgets (0.5 s = 500 ms). Dated illustrations keep old labels.

### Incubation studies: shared entry and main-workspace curation

**Analysis → Incubation study…** is the entry point for all incubation studies.
Your **Saved studies** list remains available after restarting the app. Select a
study and choose **Open selected study**, or double-click its row. **Show study
folder** reveals its location. The standard library is
**Documents/NanoScope/Incubation Studies**, with named shortcuts for existing
studies so their data can stay in place. Successfully opened and newly created
studies are remembered. **Open saved study…** starts browsing at the last available
study directory; **Create study…** starts in the library folder.

Choose **General incubation**, **Zn incubation**, **Cu incubation**, or **Acid
incubation**, give the study a name and optional sample, and choose **Create study…**
with a new empty folder. Use **Open saved
study…** to restore an existing study with its saved method and settings, or
**Continue selected study** to return to an open study. Opening another study keeps
other open studies and their drafts available.

General, Zn and Cu use the same editable preparation, detection/review, comparison,
features/populations and figure stages. General supports future samples and conditions;
study name, sample and condition label are editable. Zn starts with reflected median
window edges; Cu starts with shrinking edges. Enter each recording's actual time,
pore diameter and identity, concentration, voltage, channels and retained intervals.
Profiles supply starting settings, not automatic identification of an experiment.
Saved workspaces retain their existing method and settings. Older markerless Zn/Cu
workspaces may display General while retaining their scientific settings. The app
does not infer the profile from filenames. Apply study metadata in **1 Sources**
with **Apply study details**; apply each recording's metadata separately. General/Zn/Cu
require a positive nominal diameter: replace placeholders with supported values;
the Acid source form allows an unresolved diameter to remain blank.
Use signal detection or the main workspace's detectors without a study model; a
trained model is optional. Acid retains its calibrated CUSUM and family-analysis
method within the same study entry point.

Choose **Curate in main workspace…** on **3 Detect / review** (General/Zn/Cu) or
**4 Review** (Acid). The prepared recording and its events open in the main event
table, Event Gallery and Inspector. Accept or reject events, edit boundaries, add
missed events, merge, and undo with the usual controls. The persistent
**Incubation study** bar names the exact recording. Choose **Save curation to study**
to commit edits using that study's measurement definitions; changed geometry is
remeasured. Then choose **Return to
study**. Returning is navigation, not another save or review confirmation.
Reentering the same current review retains unsaved main-workspace edits. Use
**Show study events** if the main window is displaying another recording. Confirm the event
selection before running dependent comparisons, populations, or figures. Saving
the main project preserves its workspace; later edits require saving to the study
again.

The General/Zn/Cu workspace also retains **Use existing main-workspace detections** for
importing a compatible full-recording Schmitt, CUSUM, ML or Reconciled result on
the original ABF and channel after preparation. The **Advanced: original Zn
reference recipe…** entry reproduces the fixed student notebook and opens its old
result bundles; its automated Run study action uses that recipe. See
[Incubation studies](INCUBATION_STUDIES.md) for this reference method.

Imported acceptance decisions drive the incubation comparisons and features.
The study recalculates its own measurements and retains the original table's
columns with a `source_` prefix. Each import is a snapshot: later main-workspace
edits require **Save curation to study** again (or another explicit import). On **3 Detect / review**,
use **All candidates**, **Accepted only**, or **Rejected only** to find events,
then **Accept selected** or **Reject selected**. When the selection is ready,
click **Use reviewed events for analysis** for each included recording before
comparisons, waveform features, clustering, or mixture fitting. This approves
the current selection without changing its decisions; it does not claim that
every row was individually inspected. Repeat confirmation after acceptance,
boundary, preparation, or measurement changes, then recompute dependent analyses
and figures. Older workspaces' saved results remain viewable immediately, but
new analysis requires this explicit confirmation.

For Acid, use **Confirm event selection for analysis** on **4 Review** for every
primary recording. If reviewing families, choose **Build event families for review**,
inspect and accept/reject the groups, then confirm the revised selections. Choose
**Analyze confirmed event selections** on **5 Analyze**, then **Generate study
figures** on **6 Figures**. Acceptance-only review retains frozen family assignments;
boundary edits, additions, deletions and merges require the study's remeasurement
and invalidate affected family analysis. Rebuild before interpreting a changed
population. Saving a main prepared-trace measurement does not replace the Acid
method's calibrated amplitude, polarity or exposure definitions.

To curate whole waveform groups after a first fit, use the cluster review controls
at the top of **5 Features / populations**:

1. Choose **Pooled clustering** or **Selected-recording mixture**. New runs load
   their memberships automatically; use **Load saved clusters for review** for an
   older saved result. Select **K-means**, **HDBSCAN**, or **Mixture populations**,
   as available, and check the recording domain in the summary table.
2. Select one or several cluster rows. **Show events in selected clusters** lets
   you inspect their events against the source trace. **Unassigned / no waveform
   features** contains events absent from the saved assignment map; HDBSCAN
   **Noise (-1)** is a distinct label, not an automatic rejection.
3. Use **Accept selected clusters** or **Reject selected clusters** to change the
   selected groups. **Keep only selected clusters** accepts them and rejects the
   other events in that snapshot's recording domain, including unassigned events
   unless their bucket is selected. Pooled actions affect only the snapshot's
   recordings; mixture actions affect only the fitted target recording.
4. Refine individual decisions if needed, then click **Use cluster-reviewed
   events for analysis** to confirm the displayed recording domain. Confirm any
   other included recording whose review is pending. Run **Compute recording
   comparisons** and/or **Extract reviewed-event waveform features**, followed
   by the desired clustering or mixture fit, then regenerate the affected figures.

Cluster and individual actions edit the same `accepted` selection: the last action
wins for each affected event, while the original automatic `passes_gate` remains
unchanged. Acceptance edits invalidate dependent results but retain the review
memberships, so rejected groups can be accepted again. Fresh measurement,
detection, or a main-workspace import retires those memberships; new clustering
or mixture results replace the corresponding review map. Cluster numbers belong
to one saved method and run, may change on a subset refit, and are not molecular
identities. Saved plot styles persist when regenerating figures; inspect colors
again after a refit because a new label may describe a different group.

Importing different sources, outdated results, or partial or masked analysis
ranges is refused. A prepared review trace is saved inside the study workspace;
keep that folder available when saving or reopening a main project that uses it.
Follow the [curation click path](MANUAL_ZN_WORKFLOW.md#5a-curate-with-the-main-analysis-tools-before-comparing-recordings)
or [the complete manual Zn-insulin guide](MANUAL_ZN_WORKFLOW.md) to reproduce the
four recordings using the supplied student model. The [manual Cu-insulin guide](MANUAL_CU_WORKFLOW.md)
uses the Cu notebook's model-free Schmitt route and its own measurement settings.

In **6 Figures**, select a saved figure and choose **Style selected figure…**.
The editor uses the shared **Format** inspector for panel titles, axis labels and series colours.
Select the element in the object list or on the figure; edits use the same appearance history.
**Study details** retains study save/export actions without a second wording or colour editor.
Use **Save styling to study** to preserve the figure and settings. The editor draws the figure in Arial unless you choose a font, and
**Reset all figure styling** leaves it in Arial, not in the font the study drew it in. A font is
drawn as a list: the family you chose, then those of its stand-ins that are installed (for Arial:
Helvetica, Liberation Sans, Arimo, TeX Gyre Heros, Nimbus Sans), then matplotlib's own sans-serif,
serif or monospace face, then DejaVu Sans; a character one face lacks is taken from the next that
has it. Saved styles return on reopening and apply again when regenerating the figure group, and a
figure that has a saved style is then drawn in Arial unless a font was chosen, whatever else the
style holds (even nothing); a figure with no saved style is left in the DejaVu Sans the study draws
it in, so one regenerated study can hold both. Styling keeps review approval and does not rerun
detection, waveform features, clustering, or mixture fits. **Export image…** and
**Save figure bundle…** export an individual figure. **Save snapshot to project…**
adds it under Figures ▸ Snapshots for composition; use **Save Project** in the main window
to persist that saved entry as part of the project.

### Analysis home: find a tool before opening it

Open **Analysis home** from the launcher, the **Analyze** workflow step, or the **Analysis** menu.
It remains available from the Explorer's **Analysis home** header button. Project figures use
the Figures list; the old tool-tab row is hidden.
You can open it without a recording or any detected events.

The catalog lists all eight analytical pages, **Event gallery**, **Report figures**, **Figure
Library**, and **Guided first analysis**, including tools you have never used. Search by tool,
plot type or input, such as `ECDF`, `conductance` or `events`. Selecting a name only shows its
purpose, required inputs and current availability. Choose **Open…**, double-click the list item,
or press Enter on it to request that tool. An unavailable tool explains its requirements and
does not open. Availability is checked again when you act. Tools that cannot open yet are shown
in grey; hover over one to see what it needs. If a tool you choose cannot open, the Explorer
returns to Analysis home with that tool selected and a banner saying why. The banner goes away
when you dismiss it, open a page or another tool here, or the tool becomes available.

**Browsing, searching and refreshing availability do not construct analytical pages or run
calculations.** **Refresh availability** on the home page is different from
**Update plot ▾ ▸ Refresh from recordings**
on an analytical page, which can update that page's result. Noise and pore-characterization
tools have their own input requirements; event detection is not a prerequisite for opening
Analysis home or examining a noise spectrum.

**Three different kinds of navigation:** the main-window Inspector's four tabs contain
the preparation, detection and measurement controls; the separate Explorer has one tab for each
opened analytical tool; its right inspector shows **Data & analysis** or **Format** for that tool.
Switching an inspector tab or expanding a group only changes which controls are visible. For a histogram or fitted overlay choose **Distributions**; for ECDF, survival, box or
violin choose **Distribution summaries**; for facets, a pair matrix or strip/swarm choose
**Comparison figures**. The last two are available through Analysis home or the Analysis menu,
even though they do not have individual buttons in the short launcher row.

Opening a tool is a distinct action from browsing its description: a live Distributions,
Event waveforms or Noise spectrum view may calculate immediately. On the two opt-in pages,
**Update plot** and **Refresh from recordings** execute the page's generation action, not a read-only availability check.
Read the displayed source and result state before using it.

### Guided first analysis

Choose **Guided first analysis…** from **Help** or the Analysis home catalog.
The guide is modeless: keep it beside the workspace and move between its seven steps while
using the normal controls. The first time NanoScope runs, when no preferences have been saved
yet, it opens this guide once by itself; it does not open by itself again.

1. **Open a recording.** Select the current channel and identify the active recording.
2. **Verify acquisition and units.** Check sampling, gain, offset and current units against
   acquisition records rather than trusting a non-default setting.
3. **Inspect noise and baseline.** Examine a quiet region, measure the open-pore reference,
   inspect any proposal, and apply it only after deciding it is appropriate.
4. **Detect candidates.** Inspect the actual settings and active processing chain, then run
   detection yourself.
5. **Review the events.** Compare boundaries, baseline and waveform shape with the trace.
   Acceptance by an analysis mask is not a record of human review.
6. **Make a figure.** Choose the sources and metric, generate the intended result, then adjust
   appearance and inspect its units and interpretation.
7. **Export and save.** Distinguish exporting a picture, saving a Figure Library snapshot or
   bundle, and saving the resumable project with its required source files.

Each guide button opens the relevant existing control or explicitly requested action. Opening
the guide, changing steps and checking **I checked this step** never sets scientific parameters,
applies calibration, starts detection or fits a model. The checkmarks are learning notes, not
certification; they reset when the selected recording context changes.

Opening another Inspector tab may mark the project unsaved because the existing workspace
saves which tab you were viewing. This is view metadata, not a change to scientific settings,
results or review decisions.
An explicit tool-opening click can still compute that tool's normal live view, for example a
Noise spectrum or Distributions view. The no-computation guarantee concerns reading and navigating
the lesson, not every tool action it offers.

For practice, step 1 offers **Create synthetic practice recording…**. Creation is an explicit
choice with a file destination. The generated CSV has a required **SYNTHETIC-** filename prefix and is
opened alongside existing recordings, not substituted for experimental data. It contains noise,
slow drift and four artificial blockades. Its generator settings are explained in the guide;
they are not promises about detector output or a validation benchmark. The synthetic file's
current values are already pA, but CSV units still need declaring when necessary. Never copy
the practice calibration to a real recording without checking the acquisition conversion.
The final normalized filename is checked for overwrite conflicts, and a practice recording
cannot replace a recording that is currently open.

### The Inspector's four tabs

- **Recording.** **Calibration** is at the top: gain, offset, target units, **Treat this channel as**
  and **Apply**. **Checks (voltage, conductance)** opens to the raw and calibrated statistics, the
  command-voltage check and the open-pore conductance. Under **File** are the sample rate, the length
  and the channel count in one line, **Sample rate / time unit…**, and **File details** with
  everything else the file declares. **Notes** and **Issues** appear when there are any.
- **Signal.** One row for each filter: tick it to use it, and click its setting to edit it in the
  Preprocess workspace (§5). The filters used less often are folded under **More filters**, which says
  how many of them are on. Below are the **Open-pore baseline** (§5a) in use, **Show on trace**,
  **Edit baseline…** and **Compare methods…**.
- **Detect.** Choose the **Detector** at the top: **Schmitt trigger**, **Sequential CUSUM** or
  **Machine-learning model**. The page shows that detector's main settings. **More settings** holds the
  ones that are rarely changed, with their values in one line while it is folded, and **Check these
  settings** holds **Suggest settings…**, **Sweep threshold…**, **Null control…** and **Recovery
  map…**. The run button stays at the foot of the page, under a line that says which filters it will
  use; that line turns amber when **Normalize** or **High-pass** is on.
- **Manual.** **✎ Add events (E)**, the cursors, the preview of the event they would store, and the
  statistics of the selected region (§8).

What you fold or unfold is remembered. Folding hides settings and never changes them.

Results are shown in the **Results** panel under the trace, on its **Events** tab;
it also has **Summary**, **Fits** and **Detector score** tabs.
**Add event** (Ctrl+M, or **D** on the trace) files the region selected on the trace as a hand-made
event in the table shown in the Results panel, or in the channel's own **Manual** table when there
is none (§8). When the recording holds more than one table, the **Event table** selector — **Table**, at the left of the Results panel's toolbar —
chooses which stored table is shown; changing that selector changes only the view and does not
replace or merge any result. The table and the **Detector** list go together: choosing a table shows
its detector's settings, and choosing a detector shows its table when it has one.

### What the status indicators mean

**Current** means a displayed result matches its tracked source and settings, not that its
calibration, event review or scientific interpretation has been validated. **Stale** means the
source or settings changed after the visible result; inspect the difference before refreshing.
**Saved snapshot** identifies a frozen result displayed without recomputation. These definitions
are available in the Explorer status tooltip and on Analysis home.

The calibration chip distinguishes **Default gain settings** from **Gain settings entered**.
Neither certifies the amplifier conversion, physical units or open-pore reference. Defaults can
be appropriate for already calibrated input, and an entered gain can still be wrong.

The workflow's event counts distinguish candidates accepted by the analysis mask from rows
with a recognized human-review record. Unknown legacy review status stays unknown rather than
being counted as reviewed. The Curate completion mark requires review records for all candidate
rows and no unresolved conflicts; it still does not establish molecular identity or detection
accuracy. Guide checkmarks are separate from these event-review records.

These additions are intended to make the workflow easier to discover and explain. No formal
newcomer usability study has yet established a learning-time or error-rate improvement.

Menus: **File** (Open, Open/Save Project, the **Export** submenu, Create segment from selection,
Close recording, Quit), **Edit** (Undo / Redo — §9b), **View** (Overlay/Stacked, Zoom Back/Forward,
Reset zoom, drag mode, Panels), then three menus in the order of the workflow strip:
**Detect** (Preprocess workspace, Run detection, Batch detect, Load ML model, Run ML detection,
Measure event, Add event from cursors), **Events** (Event inspector, Event gallery, Event labels,
Reconcile detector results, Discard this detection table, Compare baseline estimators — §9a,
Convert old measurements to events, Copy hand-made events to) and **Analysis** (Analysis home,
Distributions, Distribution summaries, Comparison figures, Event waveforms, Fit sub-state levels,
Subpopulations, Noise spectrum, I-V / conductance, Voltage dependence, Incubation study, Figure
Library). **File ▸ Export** holds what NanoScope writes for use elsewhere: events, the processed
trace, event statistics, training data, sub-state levels, and the report and density figures.
**Guided first analysis** is under **Help**. **Window** lists the windows NanoScope opens — the main window,
Event inspector, Event gallery, Analysis Explorer (with one indented entry per open page), the
Figure Library compatibility entry that routes to Explorer, Preprocess workspace, and — once opened this session — Guided first analysis, User guide, About
NanoScope, the Incubation study launcher and the Original Zn reference recipe — with a check mark
beside each one on screen; choosing one opens it or brings it forward through the same door as its own menu
item. It also holds **Bring All to Front**, **Dock Event inspector beside the trace** (§9) and
**Reset Window Layout…**. Child windows reopen where you last left them (size and place,
remembered between sessions and brought back onto the screen you have now).

**Help** opens this guide in a window of its own: **User guide…** from the beginning, **Keyboard
shortcuts…** at §13. Both open the same window, which only shows the guide and can stay open beside
the workspace; its contents list jumps to a section, and a link to a file or page outside the guide
does not open (it says so). In a copy of NanoScope that does not include the guide, both entries
are greyed out and say so.

Closed a dock by accident? Reopen it from **View ▸ Panels ▸ Recordings / Inspector / Results**
(**⇧⌘R** toggles Results), or put everything back with **Window ▸ Reset Window Layout…**, which
asks first, returns the panels to their opening places and sizes and the Event inspector to its own
window, and forgets remembered window sizes (your analysis is not changed). While the Results panel
is closed, a new detection or a table turning stale is announced on the status bar; the panel is
never re-opened for you.

---

## 2. Loading recordings

**File ▸ Open…** (Ctrl+O), or drag a file onto the window. Multiple files can be open at once and
compared. Supported formats:

| Format | Notes |
|---|---|
| **Axon ABF** (`.abf`) | Read via `neo`. These are ABF‑v1 float recordings; the standard `pyabf` cannot read them. A different `CPYA` variant is detected and refused with a clear message. |
| **HDF5** (`.h5`, `.hdf5`) | Flat `/current`, `/voltage`, `/conductance` datasets. Units are **not declared** in the file, so they are reported as unknown and you set them in Calibration. Traces are stored as float32; a float64 file whose live values sit below float32 range is not silently flushed to zeros — the downcast is audited and the Issues box names the flushed channel ("…nonzero but below float32 range"). |
| **TDMS** (`.tdms`) | Modern LabVIEW layout (sample rate known) and a legacy layout (rate **unknown** — the x‑axis is then in samples and detection is disabled honestly). Channels stored as raw **Volts** are flagged as such. |
| **Text** (`.csv`, `.txt`) | Trace tables: column 0 is the time base, every other column is a signal. Quoted fields are read the way Excel writes them, so a header like `time,"current, pA"` and fully quoted numbers are ordinary input, not damage. A column literally named `current`/`voltage`/`conductance` sets the channel *kind* (so a CSV's current column is analysable); units still stay unknown until you set them. The **time column's header may name its unit** — `time_ms`, `t_us`, `Time (ms)`, `time_s` — and the column is then read in that unit (a Note on the Recording tab says so). A bare `time` is read as seconds; the Issues table below says what happens when that cannot be right. |

**A file with the wrong extension is told what it is.** Open an HDF5 recording named `.abf`, an ABF
named `.csv`, or either of them under a name this app has never heard of — `.dat`, `.bin`, or no
extension at all, which is what an acquisition script or an archive tool leaves behind — and the
message names the format its bytes really are and which extension reads it here, instead of the
decoder's own words for a file that is not damaged at all. A `CPYA` ABF is named the same way but
without the rename advice, because renaming it will not make this build read it. (A file of plain
*text* under a binary extension is the one case left unnamed: "these bytes are text" is not "these
bytes are a trace table", and this app will not tell you to rename your notes.)

**A file that cannot be opened at all says which of the four things went wrong**, in the same
words whatever the file is called: *is no longer there — it was moved, renamed or deleted, or it
lives on a drive that is not mounted*; *is a folder, not a file*; *cannot be read: permission
denied*; or — the one failure that lives in the process rather than on the disk — the app has run
out of file descriptors (EMFILE/ENFILE), which is named as exactly that instead of blaming the
recording as damaged. Being a folder is reported ahead of a permission problem even though opening a locked
folder is technically a permission error, because `chmod` will not turn a folder into a recording —
the message you are given is one that stays true after you act on it. None of these is described as
a format problem: the app does not tell you what is inside a file it never managed to read.

**Channels.** For a typical ABF the reader finds a dead channel (all-quiet), a voltage channel, and
a current channel; the **current channel is selected automatically** on open, so detection and
measurement point at the right signal from the start. A current channel that never leaves zero by more
than 8 of its own smallest steps (an unused input, or an idealised trace) is passed over when another
one does: it is not selected, drawn or batch-detected, and you can still tick it or select it by hand.

**Large files.** Recordings up to ~15 M samples/channel (≈300 s at 50 kHz) open and pan smoothly.
Above that soft ceiling the app warns and offers to **load a sample range** instead of the whole
file. Trace rendering uses peak-preserving min/max decimation, so a one-sample spike is never hidden
when zoomed out. A partly loaded recording is labelled in the Recordings panel — *(partial: samples
30,000,000–31,000,000)*.

**A partial load carries the window's own experimental time.** Load samples 30 M–31 M of a 50 kHz
recording and the trace starts at **600 s**, not at 0 — because that is when those samples were
acquired. In builds before this one only the HDF5 reader got this right; ABF, TDMS and CSV windows
all reported the *file's* origin, so every experimental time from a windowed load was `start / fs`
seconds early — **600 s early** on the window above. **Whole-file loads are unaffected and always
were**, so a number you wrote down from a complete load needs no revisiting; a number taken from a
partial load in an older build does.

For a CSV the window's start time is **read out of the file's own time column** at that row, not
computed from the sample rate — so a recording whose acquisition paused, or that was concatenated
from segments, is still placed where the file says it was. (A unit the column's header declares —
`time_ms` — scales that start time to seconds along with the rest of the column.)

**Two clocks, and the app labels both.** The app does *not* put every time on one clock, on purpose,
and reading a number off one surface into a control that wants the other is how a headline noise
figure came out 5.7× wrong on these recordings. The two are:

| Clock | Zero at | Where you see it |
|---|---|---|
| **Instrument clock** | the experimental time the acquisition software wrote into the file | the trace's x-axis, labelled *ms · instrument clock* (hover it for this recording's t₀), its cursor crosshair, and **t₀** in Inspector ▸ Recording ▸ File details |
| **Recording clock** | the **first sample that was loaded** | the event table's **Start time (ms) (t₀=0)** column (`t_start_s`, in seconds, in an export), a hand measurement's start time, and any window you type into a panel |

So on the 30 M–31 M window above, the crosshair reads ≈600000 ms while an event 2 s into the window
has a start time of 2000 ms, not 602000. A **segment** cut from that window starts its own clock at 0 as
well, and names its parent time in its label — *samples 300,000–340,000 · t₀=606.1s*. Every control
that shows or takes a time says which clock it is in; when in doubt, read the label rather than
assuming, and hand a selection between surfaces by dragging it on the trace rather than by typing
the number.

### Read the Issues box

**Inspector ▸ Recording** ends in **Notes** and **Issues**. Notes are advisories (a fallback text
encoding, a channel stored in raw Volts). Issues are the ones that matter: *this recording is not
what it looks like.* The box is not decorative, and a file that shows nothing there was read clean —
it is never "not checked".

What turns up there:

| What happened | What the Issues box says |
|---|---|
| **A truncated TDMS** — the acquisition or the copy stopped mid-file | Which segment it stops inside, how many samples survived, and that *every duration, event rate and capture rate computed here belongs to those samples, not to the recording you started*. Do not pool it with complete files. |
| **A CSV or HDF5 whose loaded timestamps are invalid or change interval** | Every loaded timestamp is checked, including chunk boundaries. An invalid or nonuniform clock leaves the sample rate **unknown**, uses a sample-index axis, and disables seconds-based analysis. Clean selected windows remain usable when their own clock is valid. The quick opening probe is preliminary; it cannot establish that the middle of a file is sound. |
| **A channel that exists and was refused** | The dataset's name and the reason, so a missing channel is never indistinguishable from a file that never had one. |
| **A non-UTF-8 text file** | Which encoding was fallen back to and why — Latin-1, or UTF-16, which is what Excel's "Unicode Text" and LabVIEW write by default. A clean fallback is a **Note**; it becomes an **Issue** only when the decode was lossy, i.e. characters in your file did not survive. Either way the interval and span checks above still run on a UTF-16 file, which they did not always. |
| **A text file whose header states another sample interval than its time column steps by** (a data-logger export with a header block, say) | Both intervals and both rates, and that *the header's rate was used*. It is said when the two differ by more than 0.1 %. |
| **A load window that outran the file** | What was asked for, where the file actually ends, and the consequence that matters: *if this window came from a saved project, the recording is not the length it was when that project was saved.* |
| **An HDF5 `/time` longer or shorter than the signal** | How far past (or short of) the last sample the file's own clock runs, and that the samples that exist are what every duration here is computed from. |
| **A time base that cannot be in seconds** — an HDF5 `/time` or a CSV time column with an undeclared unit, stepping by 100 or 20,000 per sample, which is what an exporter logging **microseconds or nanoseconds** writes | The step it measured, the rate that would imply (`0.01 Hz` — less than one sample per second), and that the unit is declared nowhere in the file, so it is **not guessed**: the sample rate is left *unknown*, the x-axis is in samples and detection is disabled, rather than every duration and dwell time being wrong by a factor of a million in silence. The interval it measured is kept, so the one missing fact — the unit — can be declared under **File info ▸ Sample rate / time unit…** (below); or re-export the time base in seconds. |
| **A time base that may not be in seconds** — an undeclared CSV time column or HDF5 `/time` whose measured rate is below **1 kHz**, which is what a column in **milliseconds** reads as (10 µs steps written as `0.01` per row read as 100 Hz, uniform and self-consistent) | The step and the rate as read, that no recording this app is written for is sampled that slowly, what the rate is if the column is in milliseconds or microseconds (1,000× or 1,000,000× higher), and that the measured rate was **kept as read** — nothing was converted by a guess. Settle it: for a CSV, name the unit in the column header (`time_ms`); for either format, declare it under **Inspector ▸ Recording ▸ Sample rate / time unit…** (below). A header that names the unit is read as declared and never raises this. |
| **A TDMS whose channels declare different start offsets** | Each channel's declared `wf_start_offset`, and which one the recording's t₀ was taken from. Dwell times are unaffected; only the absolute experimental time this recording is stamped with. (Different *sample rates* across channels are refused outright instead — see the TDMS row above.) |
| **A calibration that destroyed the channel** | A gain large enough to overflow the 32-bit sample format, named with the number of samples it turned to `inf` (§3). This one is damage the *app* did, and it is listed beside the load's own findings. |
| **An HDF5 `/time` that exists but cannot be used** — fewer than two samples, or not monotonic | That it is present and unusable, with the reason (*it holds only 1 sample(s), and at least 2 are needed to measure a sample interval*), and that the sample rate is left **unknown** rather than guessed. |

**An integer `/time` dataset in an HDF5 file is read as whole seconds, and the Recording tab says so** — as
a **Note**, not an Issue, because the file may well be right: *"/time is stored as int32 — an
integer time base, read as whole seconds (50,000 Hz). If this file's clock is in milliseconds,
microseconds or nanoseconds, every duration and rate here is wrong by that factor: re-export /time
as float seconds."* This is the one advisory in the Notes list worth reading like an Issue. The file
opens, every shape is right, and nothing on screen looks out of range — the numbers are simply off
by 10³, 10⁶ or 10⁹. LabVIEW and hand-written exporters are the usual sources. The app will not guess
the unit for you; re-export `/time` as float seconds, or declare the unit on the Recording tab (below). (A
clock so far out that it cannot be seconds at all is a different case and *is* an Issue — the row
above about microseconds and nanoseconds; one that reads below 1 kHz is asked about, the row after.)

**Declaring the time base yourself — Inspector ▸ Recording ▸ Sample rate / time unit…** When the
file does not say what its time column is in, says it wrongly, or declares no rate at all (a legacy
TDMS), you can say so once per recording: *the time column is in milliseconds / microseconds /
nanoseconds / seconds* — the rate and the start time t₀ move together, so the recording's clock
stays self-consistent; it is offered for a rate that was measured from a time column, including
one the floor refused — or *the sample rate is N Hz*, the only option for a file whose rate came
from a header or that has no time base at all (t₀ is left as read, except for a refused column,
whose t₀ is in an unknown unit and becomes 0). The dialog shows the time base **as read** beside
the declaration, previews what the recording would read as, and refuses anything that is not a
finite positive number. Once applied, File details prints the declared rate with the provenance
`user` and the file's own reading beside it — `100,000 Hz · user (file: 100 Hz · measured)` — so an
override is visibly an override; the status bar prints the declared rate and its provenance. The
declaration is **saved with the project** and never written beside the raw file; *Use the file's
own time base* removes it, and **Edit ▸ Undo** takes back a declaration or its removal (§9b).
Detections already made on the recording keep the rate they were
measured at and are marked stale (*Times stale — sample rate changed*), never silently re-scaled:
re-run them under the declared rate. A Manual table is marked the same way and its **Rebuild**
re-measures every event under the declared rate; an old saved measurement gets the same ⚠ on its row.
Segments cut from the recording follow its declaration, live and when the project is reopened —
the declaration is made on the recording, never on a segment.

---

## 3. Calibration

**Calibration**, on the **Recording** tab, applies a linear transform per channel: `calibrated = raw × gain + offset`,
with a target-units label. It shows a live **raw-vs-calibrated** table (median / min / max / span)
and a **command-voltage check** that reconciles the measured voltage against the nominal applied
voltage.

Nothing you type is committed until you press **Apply** (or Return in a field, or **Ctrl/⌘+Return**
anywhere in the tab). While the gain, offset, units or *Treat this channel as* differ from the
channel's calibration, the button reads **Apply ●** (*There is an edit to apply.*); after Apply,
Reset or Undo it reads **Apply** again.

- For ABF recordings the **voltage channel**'s default gain is **detected from what the channel
  reads**, not assumed, because files store it two ways. A channel reading past 1,200 mV cannot be a
  bias anyone applied to a nanopore, so its raw values are stored 10× too large and it opens at a
  gain of `0.1`; you can see this reconcile in the command-voltage check (e.g. raw −5999 mV × 0.1 =
  −599.9 mV vs a nominal −600 mV). A channel that reads a plausible bias (75.07 mV on a 75 mV run)
  is taken as it is and opens at `1.0`. Either way the channel's note says which was taken; check it
  against your protocol.
- The **current channel** defaults to a gain of `1.0`. **This is the key calibration to set for your
  rig.** Until it is correct, the current axis is in raw units — detection and dwell are unaffected,
  but absolute blockade depths (pA/nA) and conductance are not physically scaled. Edits apply live
  and re-render the trace without a reload.
- The **units** are a label. Correcting them changes no number, and the tables measured under this
  gain and offset take the corrected unit. When the gain or offset changes, an existing table keeps
  its numbers and the unit they had, and the project remembers that unit. A project saved by an older
  build does not: such a table then says the unit it was detected with.
- **Treat this channel as** is the other half of the same correction. The units box says what the
  numbers *mean*; this combo says what the channel *is* — leave it at *"as the file declares"*
  unless the header is wrong or silent. It changes no number and reaches no sample (it is not part
  of the calibration fingerprint, so there is no live preview of it): it decides what the channel
  **is to the whole app** — which **pane** it draws in and which **overlay group** it shares, and,
  because the whole pipeline resolves a channel's kind through this one override, which channel
  **Detect**, **Detect ▸ Run detection**, **Batch detect**, **Estimate window settings**,
  **Noise spectrum** and **I-V / conductance** act on, and what the calibration chip and the workflow strip
  say — once *Apply* commits it. They all ask the same resolver, so *current* on an undeclared
  channel makes it analysable the moment Apply lands (the Detect button goes from refused to
  runnable and the status-bar chip stops saying *No current channel*, with no reload), and *voltage*
  on a channel the file calls current switches detection off for it. A refusal your own override
  caused says so instead of quoting the header back at you: *Detection runs on CURRENT channels;
  this is a voltage channel (your Calibration-panel override; the file says current).* Without the
  override, a channel you had corrected to `pA` still sorted below the voltage, so two recordings of
  one experiment opened with their panes in opposite orders; and a TDMS whose channels are *both*
  raw Volts stays one group, sharing one pane and one y-axis, until something says which one is the
  current. The override is saved with the project; a project written by an older build carries none,
  which reads as "the header stands" and leaves the sidecar's own value alone.

**Where a calibration is stored, and its note.** *Apply* writes `<your recording>.npcal.json` next to
the raw file, so the same recording opens calibrated next time. That file carries a free-text
**note** — what the gain was measured against, when the electrode was replaced — and it is the one
field that only lives there. Projects saved by this build record the note too, so reopening a project
and pressing *Apply* no longer replaces it with an empty string. A project written by an older build
says nothing about the note, and is read that way: whatever the sidecar already holds is left alone.
Setting every channel of a recording back to its default deletes that file, so *Apply* and *Reset to
default* both **ask first, naming the file and the note**, and the status line afterwards says what
actually happened to it — including the operating system's own reason when a write fails. Clearing
**one** channel while another keeps the file alive asks the same question at the smaller scale: the
file stays, that channel's entry does not, and the note is shown in full before it goes. Changing a
gain carries the note forward and asks nothing. A calibration file that cannot be read (a slip from a
hand edit, or a file written by a later version) is not replaced without a question either.

**Reset to default resets the numbers and nothing else.** It puts back the gain, offset and units
the channel **opened with** — the app's default for it, detected as above, before any saved
calibration was applied — so a voltage channel that opened at `1.0` resets to `1.0`, not to the
`0.1` of the other encoding (Reset used to install `0.1` there, 10× on every voltage, conductance
and V-dependence figure). The channel's **note** and its **Treat this channel as** choice stay: the
note is your record of how the channel was calibrated, and the override has its own reset — set the
combo back to *as the file declares* and press *Apply*. A channel you never changed is **never
written to the sidecar**, so calibrating the current channel no longer stores the untouched voltage
channel beside it.

**Edit ▸ Undo takes a calibration back, sidecar and all** (§9b). Undoing an *Apply* or a *Reset*
puts the channel's previous calibration back, and `<your recording>.npcal.json` exactly as it was
before that step — byte for byte, a file you wrote by hand included. A file the step created is
removed; a file a Reset deleted is written back, note and all. It does not ask first;
the status line, and the Calibration panel's own line under it, name what happened to the file:
*Undone: Reset calibration · saved to pore.abf.npcal.json.* If the file is no longer as that step
left it — another channel's later step, say, or an edit made outside NanoScope — it is left as it
is, and the line says so (*… pore.abf.npcal.json left as it is: it has changed since this step. …*).
That holds while the session holds the step; undo history is not saved with a project.
An *Apply* that changes no number writes nothing when the file already holds those values. If it
does change the file (say, after opening a project whose gain differs from the file's own), it is a
step like any other, and Undo puts your file back as it was, note and all.

**A gain of zero is refused,** at the box you typed it into, with the reason. Zero is not a small
gain: it flattens the whole channel to a single constant, and every number downstream — RMS noise,
baseline, depth — becomes a `0` that looks exactly like a measurement. This is not a rule against
small gains (`1e-30` is honoured); it is a rule against the one value that erases the recording, and
a value that *underflows* to zero in the 32-bit sample format is the same erasure by another route.
A **negative** gain is normal (an inverting headstage) and is accepted. If a hand-edited sidecar or a project holds a zero
or non-finite gain, that channel keeps its default and the app names it rather than refusing to open.

**A calibration that ruins a channel says so.** A gain large enough to overflow the 32-bit sample
format turns samples into `inf`, and that damage did not exist when the file was loaded. It is now
reported in **Issues**, at the foot of the Recording tab, alongside anything the load itself found, naming the gain and how
many samples it affected. An empty Issues box means the calibration added nothing, never "not
checked". Likewise the PSD panel now distinguishes *this channel has no noise in this band* from
*this channel is a flat line*, instead of printing "Total RMS noise: 0 pA" for both.

---

## 4. Viewing the trace

- **Panes.** Channels with different kinds/units get their own y-axis. In **Overlay** mode, channels
  of the same kind+units share a pane (so the current channels from several voltage runs overlay for
  comparison); in **Stacked** mode each layer gets its own pane. All panes share the x (time) axis.
- **Adaptive Navigator.** At broad zooms the strip under the trace shows the full recording. At
  event scale it automatically becomes a **Local context · 9× view** lens: the main window occupies
  about one ninth of the strip, with nearby waveform on either side, so its shaded region remains
  easy to grab even in a long recording. Drag the shaded region's body to pan without changing the
  zoom, or drag an edge to zoom. When **Measure event** is active, the blue band in the Navigator is
  a read-only mirror of the boundary cursors; the shaded view region remains the navigation control.
- **Zoom.**
  - *Box-zoom* (default): drag a rectangle on the trace to dive into it.
  - *Mouse wheel*: moves the signal **vertically only** without changing either axis span. Scroll
    up to move the waveform up and down to move it down.
  - The **− / +** buttons in the **Scan** strip zoom out / in one step around the centre. Unlike
    Reset, **−** keeps you in local context instead of jumping straight back to the full recording.
  - **Full** in the Scan strip returns to the complete trace. **Reset zoom** (Ctrl+0) and
    trace-focused **Home** do the same.
  - **Zoom Back / Forward** (Ctrl+← / Ctrl+→) step through your view history — dive into an event,
    reject it, and pop back to where you were browsing. In the View menu they are greyed out when
    there is nowhere to go; a zoom you have just made counts at once, so Ctrl+← straight after a
    dive still steps back.
  - **View ▸ Drag draws zoom box** toggles between box-zoom and pan.
- **Scan at the current zoom.** The **◀ / ▶** buttons beside the zoomed-in scrollbar move to the
  previous / next view while preserving the current scale. Each move advances by 90% of the window,
  leaving **10% overlap** so an event at a boundary is not lost. If the Measure cursors are active,
  they move forward with the view, ready to bracket the next event. **Shift+← / Shift+→** perform the
  same scan, and **Shift+↑ / Shift+↓** zoom in / out, while focus is on the trace.
- **Crosshair.** Hovering shows, at the top of the pane beside the cursor line, the time (on both
  clocks when they differ), the value at the nearest sample in the channel's units, and that
  sample's index — *sample 5,000 (event-table index)*. The index is in the numbering the event
  table's `start_idx` / `end_idx` use: 0 is the first **loaded** sample, and a segment counts from
  its own first sample. When that is not the file's numbering a fourth line gives the file's own
  sample (*file sample 6,005,000* on a partial load) or the parent's (*parent sample 301,234* on a
  segment). On a recording with no sample rate the x axis already is that index, so the readout
  gives it once, in place of the time. In an Overlay pane the readout is about the pane's first
  layer. The readout stays at the pane's top edge when you zoom or pan under it.
- **Go to an event or a time.** **View ▸ Go to event…** (Ctrl+J) takes an event ID — the event
  table's `event_id` column, not a row number and not the Event inspector's position in its filter —
  selects that event and zooms the trace to it, as a click on its row does, even when it is already
  selected. An ID the table does not have moves nothing; the status bar gives the table's ID range.
  **View ▸ Go to time…** (Ctrl+Shift+J) takes a time **as the trace's x axis reads it**, in
  milliseconds — on the instrument clock on a recording (§2), on the cut's own clock on a segment —
  and the prompt quotes the axis label. Type the number as the axis and the crosshair show it. The
  event table's **Start time (ms)** (`t_start_s`, which a CSV export holds in seconds) counts from
  the first loaded sample; where the axis differs from it (a t₀ that is not 0, or a layer shifted for
  alignment) the prompt gives the number of milliseconds to add to a Start time, and where they agree
  it says so. The view pans to centre that time without changing the zoom, and the crosshair
  is put on the nearest sample. At the full-trace zoom there is nothing to pan, and the crosshair
  line marks the time; near either end the view stops at the end of the recording, so the time is in
  view but not centred. The status bar says which happened. On a recording with no sample rate the
  axis, and so the prompt, is in samples.
- **Detection marks.** **View ▸ Show detection thresholds** draws the levels the detector of the
  table on screen compared the signal with (§6, *Seeing the thresholds on the trace*). Dashed and
  dotted vertical lines on event edges mark boundaries moved or drawn by hand (§9).
- **ML confidence track.** **View ▸ ML confidence track** adds a thin **ML p** pane under the trace
  while an ML detector's table is shown in Results. It draws the model's probability (0–1) over the
  range the detector analysed, with the run's **enter** and **exit** thresholds as dashed lines, on
  the same time axis as the trace, which moves down to the strip. The crosshair shows **p** at the
  cursor's sample. The pane only displays the run: turning it on or off changes no event and no
  sample, and keeps your x and y zoom. It is off at every launch.
  - The curve is the model's own output. The detector compares the thresholds with that output
    after a median filter (the **smoothing** kernel under **More settings ▸ Model decode** with the ML model chosen; 1 means
    none), and its gates, merge and minimum duration act after that, so a crossing of the drawn
    line is not always an event, and with a long kernel the two can differ visibly. Hover over the
    pane for the kernel the run used and for anything the curve leaves out.
  - Samples that no model window reached (the end of the range, under the notebook presets) are
    left blank rather than drawn as 0.
  - The probability is kept for the session that ran the detector, at one byte per analysed sample
    (rounded to 1/255). **It is not saved in projects.** For a table from a reopened project, the
    pane reads *ML probability is not saved in projects — re-run ML detection to draw it*.
  - With a Schmitt, CUSUM, Manual or reconciled table on screen there is no pane; switch the
    Table selector back to the ML table to see it again. If the ML table's channel is hidden in
    the trace, the status bar says so and the pane appears when you show the channel.

---

## 5. Filtering

Filters are **pre-detection signal conditioning**. For the classical Schmitt and CUSUM detectors,
the orange trace is the exact **candidate-localization** signal: every enabled stage of the chain,
then the low-pass. Each stage is zero-phase, so it introduces no phase delay; filtering can still
reshape an event and move a threshold crossing. This matters especially for high-pass filtering.

Each filter can be enabled independently, and the fixed order is **notch → median → high-pass →
baseline drift → running mean → Savitzky-Golay → Normalize → low-pass**. The low-pass is
applied last inside the detector. The table below is ordered for reading, not for execution.

High-pass creates one deliberate exception to the single-chain model. A new Schmitt or CUSUM run
uses the orange, high-passed branch only to find candidate boundaries. NanoScope then rebuilds the
same chain with only high-pass disabled and measures the rows on that
**characterization branch**. High-pass itself therefore does not erase its DC reference; every
other enabled transform still applies. In particular, Normalize still puts the rows on its own
scale (the table below). With high-pass off, localization and characterization receive the same
samples.

### The Preprocess workspace

The **Preprocess workspace** groups three jobs without combining their settings:

- **Filters & drift** edits the classical signal-conditioning chain and previews the full chain.
- **Event reference** defines the open-pore reference for future event measurements, including
  ML event characterization. It also retains the proposal/confirmation workflow (§5a).
- **Background comparison** compares one background operation and exports full-resolution
  raw/background/corrected samples. See [Background correction workflow](BACKGROUND_CORRECTION.md).

Open it from the Inspector's **Signal** tab, **Detect → Preprocess workspace…**
(**Ctrl+Shift+F**), or the **Preprocess** step on the workflow strip. Contextual **Edit drift settings…**
and **Edit event reference…** links open the appropriate route in this same window. Closing it
hides it and retains the shared controls and form settings. **Show main trace** brings the main
window forward, and NanoScope remembers the workspace placement. **Ctrl+S** / **Ctrl+Shift+S**
save the project here; **Ctrl/⌘+Z** / **Ctrl/⌘+Shift+Z** run the same Edit Undo/Redo (§9b).

The target header identifies the current recording/channel, units and sample rate. Main-trace
display and automatic-drift controls remain outside source-specific forms, so choosing a custom
comparison background cannot hide a checked display preference or disable an active drift
stage's OFF switch. Existing results retain their recorded measurements until an explicit new
analysis. A persistent **Out of date** indicator belongs to the comparison plot; exporting a new
recipe does not make an old plot current.

These are the same authoritative controls, moved into the workspace rather than copied.
Detection, **Export processed trace** and saved projects read the same classical chain. Its scope
line reads *Used by Schmitt/CUSUM detection, Export processed trace and the Noise page's Processed
signal — not by the ML detector, which has its own (Detect tab ▸ Machine-learning model).* The **Noise spectrum** page reads
the chain only when its **Signal** is *Processed (Preprocess chain)*, and leaves Normalize out
(§11). **ML preprocessing…** opens the model's separate preprocessing on the **Detect** tab; the classical
filters do not process ML model input. The shared event reference still applies to
ML event characterization, so “separate ML preprocessing” does not mean every reference setting
is ignored by ML.

On the left, **Stages, in execution order** lists the eight stages the way they run — notch,
median, high-pass, baseline drift, running mean, Savitzky-Golay, normalize, then the low-pass,
marked *applied inside detection*. Each row shows the stage's current setting, then its role
(when a narrow column cuts a row short, the role goes first; the tooltip has it all); with a
sample rate, the low-pass row's tooltip adds its true −3 dB corner. Tick a row to enable the stage; select it to
edit it in the form below. Notices about the chain (high-pass is for localization only,
Normalize is on, a refused detrend method) appear **below** the form, so enabling a stage never
moves the control you just clicked.

### Previewing the chain: Time, Spectrum and Response

The tabs on the right preview the chain on the **window the main trace shows** (with **Follow main
trace** on; at most 2,000,000 samples — 40 s at 50 kHz — and the centre of a wider view, which the
status line says). Panning or zooming a preview turns Follow off and previews that range instead;
tick Follow again to rejoin the main trace. The previews are computed off the user interface on one
background thread, a quarter-second after your last edit, and a newer edit cancels an older
preview; nothing is computed while the window is closed. **Ctrl+1 / Ctrl+2 / Ctrl+3** pick the
three tabs.

**Time** draws the raw (calibrated) trace in grey and the processed trace in blue, with a legend:
**Overlay** puts them on one axis, **Split** on two linked axes, and **Raw − processed** shows what
the chain removed. When the chain changes the unit (Normalize) or removes DC (high-pass) the view
is forced to Split, and the processed axis names its real unit — *processed (σ, whole-trace
z-score)* or *processed (pA, DC removed by 100 Hz high-pass)* (shortened on an axis too short for
it; hover the axis for the full label). The legend sits above each plot, never over the trace.

**Window estimate versus exact.** The window is padded on each side by the chain's longest settling
or window length, so for the local stages — notch, median, high-pass, running mean,
Savitzky-Golay and the low-pass — the preview is the same samples as the whole recording,
conditioned and sliced: the status line reads *Exact for these stages · window 2000.00 ms, padded
±1470.00 ms*. **Baseline drift** and **Normalize** use statistics of the whole recording, so on a
window they are only an estimate: the status line says *Window estimate — Baseline drift/Normalize
use whole-recording statistics* and the legend says *processed — window estimate*. The padding is
capped at 2,000,000 samples a side (40 s at 50 kHz, 8 s at 250 kHz), so a very slow high-pass or
notch can be an estimate too, and then the status line names it (*Window estimate — High-pass settles over 400000 ms, longer than the
±40000 ms padding*). A view wider than the preview limit is previewed at its centre, and the status
line says so next (*centre 40000.0 ms of the 250100.0 ms view (preview limit)*). **Compute exact**
conditions the whole recording (seconds on a long file, in the background) and shows its exact
samples (*Whole recording (exact)*); it runs only when you press it, and an edit of the chain
cancels it. While it runs the button reads **Computing…** and the status line starts with
*Computing exact (whole recording)…*; if it fails it starts with *Exact pass failed: …* and the
button offers **Retry exact** (for that chain only). Right after an edit, until the new preview
arrives, the status line starts with *Updating…* and already gives the verdict of the chain you now
have, and the legend calls the curve still on screen *processed — previous chain*. The status line
keeps three fixed lines, what is happening first, so the plot never moves; hover it for the whole
sentence. The Phase, Group delay and short Step views are computed at once, so they never wait for
an exact pass; only the step of a very slow stage does, and its note says so.

**Spectrum** shows Welch spectra of the same window before (grey) and after (blue) the chain on a
log-log plot, with the frequency resolution above it (*Δf 6.10 Hz (nperseg 8,192) on a 2000.00 ms
window*); resolving mains lines needs Δf ≤ 1 Hz, which takes about a 10 s window at 50 kHz. With
Normalize on, the *after* curve leaves Normalize out (it only rescales) so both curves share one
unit. Below the plot, a list names the narrow lines in the raw spectrum — at least 10 dB above a
running-median floor a quarter-octave wide, from 20 Hz up to the low-pass cutoff (or Nyquist) —
tagging mains harmonics (*120.0 Hz · +24.0 dB · mains 60×2*). A line is placed on the harmonic
itself only when Δf ≤ 1 Hz; at a coarser resolution it is listed where it was measured
(*240.3 Hz · +24.0 dB · near mains 60×4*), because a line 5 Hz off a harmonic still falls within
one 6 Hz bin of it, and a notch on the harmonic would leave most of it. Tick lines and press
**Send to notch** (or double-click one, or press Return on it) to add them to the notch's explicit
line list through the form's own checks: the notch is switched on, a line the notch already
removes (at least 20 dB off) is marked *notched* and skipped, the list never grows past 32 lines,
and a line whose frequency the spectrum cannot place within the notch's own width (*Δf too
coarse*) cannot be sent — widen the window first. If the notch is off but keeps a list of its own,
the lines join that list and the notch **stays off** (*Notch still OFF: added … — tick Notch to
apply them*): switching it on would bring back lines you switched off, and replacing the list
would lose them. The outcome is said in the two lines under the button, and on the status bar.

**Response** has four views of the selected stage — or, with **show combined response of enabled
linear stages**, of the whole linear chain. **Magnitude** is the applied |H(f)|. **Phase** and
**Group delay** show the applied response as a solid line — every stage NanoScope applies is
zero-phase, so it is flat at 0 (a 180° step is a smoother's sign flip, not a delay) — and, dashed,
the same IIR design run once causally, which is what a hardware filter of that design would do.
**Step** pushes a unit step through the linear stages and reads off the 10–90 % rise, overshoot and
pre-shoot (a zero-phase filter rings symmetrically before and after an edge). The median, baseline
drift and Normalize are listed as *not representable as a linear response* rather than drawn.

The line headed **Active execution order** is the recipe NanoScope will actually run, including the
detector-owned low-pass in its real last position. It stays on the Preprocess card in the dock.
When high-pass is on, it instead names the **Candidate-localization order** and says that
quantitative measurement omits high-pass. The response graph says **ON · included in execution
chain**, **ON · candidate localization only** for high-pass, or **OFF · design preview only**. An
off-stage design is grey and dashed so inspecting a useful-looking curve cannot be mistaken for
enabling it.

Tick **show combined response of enabled linear stages** to replace that curve with the cumulative
response of the active linear cascade. NanoScope multiplies the zero-phase responses on one shared
frequency grid and names the stages it cannot honestly put in a fixed transfer function: median,
baseline estimation and normalization are nonlinear or data-dependent. When high-pass is on, both
this combined response and the orange trace show the **localization branch**, not the no-high-pass
branch used for quantitative measurement.

**Protocols.** The **Protocol** combo at the top of the window recalls a saved chain. A protocol is
the complete chain: picking one sets every stage, and turns off any stage it does not name — the
low-pass included. The combo shows the protocol's name only while the form still is that protocol;
the moment a setting differs it reads **— manual —**. That includes a value this recording cannot
hold — a cutoff above its Nyquist limit, say: the form clamps it, the combo reads **— manual —**
and the status bar names what changed; the value the protocol set comes back on a recording that
can hold it (see the Nyquist notes under the table below). A recall is one step of **Edit ▸ Undo**,
named after the protocol — *"Undo Recall protocol ‘Zn2-insulin (zn_30h)’"* (§9b).
**Export protocols…** writes your own protocols to a `.json` file; **Import protocols…** adds the
protocols of such a file to your library. Import never overwrites: a name you already use comes in
as *name (imported)*, a protocol identical to one you have is skipped, and a file that is not a
NanoScope protocol file, or a protocol naming a setting that is not part of the signal chain, is
refused by name. **Delete** asks first and names the protocol, with **Cancel** as the default — and
since 2026-12-17 the question is not the only way back: your saved protocols and model presets are on
**Edit ▸ Undo** (§9b), every write of them, so a deletion or an overwrite is one Ctrl/⌘Z. They are
still a preference kept on this computer rather than part of a project, which is why opening a
project clears those steps with everything else. Deleting a model preset you saved with the ML model's settings asks
the same way, says which default preset the tab falls back to, and is undone the same way.

**Copy as Python** puts a short script on the clipboard that rebuilds the processed trace outside
NanoScope: it opens the recording with NanoScope's own reader, applies the channel's calibration
(gain and offset), runs `nanoscope.analysis.conditioning.conditioned_trace` with the chain on the
form, and slices the window the main trace shows (**Follow main trace** on; untick it to keep the
last range — selecting another recording or channel drops that range, and the script then takes
the whole channel).

**When the form no longer matches the table.** If the event table on screen came from a Schmitt
or CUSUM detection and you change the chain, an orange **⚠ Chain changed** button appears in the
table's toolbar, the Preprocess card and the window's status line name the differences
(*low-pass 10000 → 5000 Hz; notch Q 30 → 20*), and **Revert to detection's chain** is enabled.
The detection's **thresholds** are compared too — start and end threshold (CUSUM `k` and `h`), min
dwell, max dwell and the merge gap — so a threshold edited after the run no longer leaves the
table looking current: the window's status line leads with it (*⚠ Settings changed: start threshold 5 → 6*).
The button then reads **⚠ Settings changed**, the window's **Revert to detection's chain** reads
**Revert to detection's settings**, and the button's menu entry **Revert form to this detection's
chain** says *settings* too. The direction is compared too, since the detector reads it
whatever the chain holds. With the Baseline drift stage off, a changed direction reads *⚠ Settings
changed: direction Automatic → Down*. With it on, the stage names it, in the notice and on the
Details list's Signal chain row. A table whose run did not record its direction is not compared on
it.
The rows are not marked stale: they are a faithful record of the chain they were detected with,
and nothing changes until you run detection again (**Run detection…** in the window, enabled
exactly when the Detect button is, or the button's menu). While the chip shows, the Detect button
reads **Detect ●** and the window's button **Run detection… ●** (their tooltips start *The form
differs from the table on screen*); they read plain again when Revert, Undo or a run makes the form
match the table. **Ctrl/⌘+Return** in the window presses Detect (not in the list of spectral
lines, which keeps its own keys). A table from the ML detector or a reconciled table is labelled as not produced by
this chain.

**Revert puts back only what differs** — the stages and thresholds the line names — and leaves
everything else as you set it. It used to rewrite the whole chain, filling any setting the run had
not recorded with its default. It never invents a setting now: when a difference is in one the run
did not record (a table made before that setting existed, say), Revert is withheld and the line
says why — *Run detection to apply it — Revert cannot restore a setting the run did not record.*
The window's **Revert** and the button's menu entry are greyed then. The same holds when the run's
frequency is above this recording's Nyquist now, after a slower rate was declared (*Revert cannot
restore the run's low-pass 10 kHz, which is above this recording's Nyquist (8 kHz)*), and the
Details list then says *Re-run to apply*. A Revert is one step of
Edit ▸ Undo (*"Undo Revert chain to Schmitt's run"*, or *"Undo Revert settings to CUSUM's run"*
once a threshold was among what it put back; §9b).

**One stage at a time.** In the Preprocess workspace, a stage whose settings differ from the
run on screen is marked in the stage list — its row turns bold amber, and its tooltip leads with
what differs — and **Revert stage** and **Reset stage** sit under the stage form, for the selected
stage. **Revert stage** puts back that stage's settings from the run and leaves the other stages
and the thresholds as they are; it is enabled only when the stage differs and the run recorded what
it would put back. **Reset stage** restores the stage's default settings and leaves it on or off as
it is — for the low-pass, whose cutoff is its on/off, that is the filter type and order — and says
so when the stage already holds them. Each press is one named step of Edit ▸ Undo: *"Undo Revert
Notch stage"*, *"Undo Reset Notch stage"*.

**Your edits stay with their table.** The form keeps what you set for each event table — and for
each recording and channel before it has one. Look at another recording, pick another table in the
Table selector or the other detector on the form, come back, and the form is as you left it,
settings you have not run included, with the ⚠ button saying how it differs from the table;
switching used to re-seed the form from the stored run and throw those edits away. A table you have
not edited is seeded from its stored run, as before. A run you start from the form — **Detect**,
**Run ML** or **Re-measure depths** — settles its edits, since the table then is what the form says.
A setting you change, undo or redo while **Detect**, **Run ML**, **Re-measure depths**, **Batch
detect** or the stale line's **Re-run** is still working was not part of that run: it stays on the
form when the run lands. The stale line's **Re-run** and a batch run replay a stored run instead,
and, like an Undo of a curation step, leave the edits where they are. A recording's first table
keeps them too, unless a run made it from them. Settings you changed before it and did not run stay
on the form, marked edited, over the table a batch run or a hand-made event gave the recording. They
are that table's first steps in Edit ▸ Undo (§9b), and the next Detect takes them with it. Closing a
recording drops its edits; the rest are saved with the project (§11a).

The Inspector's **Signal** tab switches the filters on and off and opens the workspace at
**Filters & drift**, **Event reference**, or **Background comparison**. The expanded workspace
keeps the active display/processing state visible across these routes. It uses a contextual
primary action for each job: run detection, propose/accept reference windows, or update a
comparison. There is no universal Apply action that changes all three.

| Filter | What it does | When to use it |
|---|---|---|
| **Low-pass** (8-pole Bessel) | Removes high-frequency noise above a cutoff. Applied inside the detector so rise-time and filter-limited flags stay correct. | Almost always — set the cutoff to your acquisition bandwidth. |
| **High-pass** (Butterworth/Bessel) | Removes very low frequencies / DC drift from the **candidate-localization branch only** for new Schmitt/CUSUM runs. Baseline, depth, fractional depth, mean/max deviation and SNR are measured on the otherwise identical branch with high-pass omitted. High-pass still reshapes the candidates: start/end, dwell and rise/fall remain boundary-dependent, and ECD uses high-pass-derived integration limits. | Locating candidates in special cases only; prefer *Baseline drift* when you need drift removal without high-pass boundary distortion. |
| **Notch** | Removes mains hum at a frequency (default 60 Hz) and its harmonics. | When line pickup contaminates the trace. |
| **Savitzky-Golay** | Polynomial smoothing that preserves peak shape better than a moving average. | Gentle smoothing without a hard low-pass. |
| **Running mean** | Simple moving average. | Fast, coarse smoothing (blurs edges). |
| **Median** | Sliding median. **Removes impulse/spike noise while preserving square event edges.** | Despiking a noisy trace before detection. |
| **Baseline drift** | Estimates the slow open-pore level and *subtracts the drift*, keeping event depths intact (not a high-pass). Methods: block-median, percentile, ASLS. | Long recordings with electrode/temperature/clogging drift. |
| **Normalize** | Rescales the whole conditioned trace onto a **dimensionless** scale — `z-score`, `robust z` (÷ the same 1.4826·MAD sigma the detector thresholds on), `min–max` → [−0.5, +0.5], or the clipped `model input` transform. Applied **last**, after every other stage. **It divides the picoamps out:** the amplitudes, baselines, noise and charges of a detection made with it on are multiples of that scale. The event table, the Summary, the event windows, the figures and the exports name it in place of pA: *σ* (z-score), *noise σ* (robust z), *fraction of span* or *model input*. So do the detector studies and **Suggest settings…**. Column names such as `depth_pA` stay. The trace itself stays in pA, so the Event gallery draws each tile on its own scale (unless **Trace** is the detrended one), and fitted sub-state levels are shown in the Event inspector and not on the trace. `frac_depth`/ΔI/I₀ is measured from where zero current lands on that scale, so it is the ratio on the recording itself. The model input is clipped: there the ΔI/I₀ of a clipped event is a lower bound, and boundaries or counts can move. A detection made with Normalize on by an earlier version divided by the baseline's distance from the middle of the scale instead of from zero current; its ΔI/I₀ is wrong, stays as it was stored and needs a new Detect. **ML** and **Manual** tables are measured on the calibrated trace, in its own unit. Off by default; while it is on an amber banner stays up under every stage of the Preprocess workspace, and the Preprocess card says so. | Feeding a model, or putting recordings on a common scale — **never** to measure a conductance. |

Notes:
- The **Baseline drift** window must be *much longer than your longest event* (it flattens drift, not
  events). Of its methods, **block-median** and **percentile** flatten drift effectively; **ASLS** is
  a stiff global fit and is weak at default settings. Percentile, ASLS and the event-masked median
  set the events aside on one side: the one **Direction** says or, on Automatic, the one **Detect**
  measures. A table made on auto by an earlier version is rebuilt with that version's quicker vote.
- The low-pass and Savitzky-Golay are both smoothers — usually you use one or the other.
- A result restored from an older NanoScope build has no dual-signal marker. If high-pass was on,
  its baseline and amplitudes really were measured on the zero-DC trace. NanoScope keeps those old
  rows reproducible, labels them candidate-only, and tells you to re-run; it does not silently
  reinterpret them as measurements from the new branch.
- A narrow low-frequency notch can require a very long end-settling pad. The Notch response note
  reports the pad in milliseconds and in samples per side before you run. NanoScope refuses a pad above its
  2,000,000-sample safety limit rather than attempting a surprise allocation; remove or raise the
  lowest-frequency notch line, or reduce Q.
- Rise-time measurement is likewise refused above a 2,000,000-sample impulse probe. This protects
  the app from an accidental resource spike; choose a physically meaningful bandwidth/order rather
  than interpreting an unbounded probe as extra precision.
- **The preview says why it is empty.** A ticked box that draws nothing used to be the only symptom
  of an over-Nyquist cutoff, a detrend window longer than the trace, or a legacy TDMS with no sample
  rate. Now an amber line under the toggle names the reason — *processed-trace preview unavailable:
  sample rate unknown — the filter stages are designed in Hz and seconds, so the processed trace
  cannot be computed for this recording (detection is disabled for the same reason)* — or repeats
  the failing stage's own complaint. With a known rate the three frequency spins are also capped at
  that recording's Nyquist, so a 100 kHz cutoff carried over from a faster file is pulled down
  instead of poisoning the next run.
- **A clamp is said out loud, and what you set comes back.** On a recording too slow for a frequency
  on the form, the box reads its ceiling and the status bar says so — *Low-pass 20 kHz is above this
  recording's Nyquist (12.5 kHz); the form now reads 12.4999 kHz.* — because a run there would use
  what the box reads, not what you set. The form remembers what you set: back on a recording that
  can hold it, the box reads it again; on one that cannot, it reads that recording's ceiling. The
  line names only a stage that is on (the notch only while it uses its base frequency and
  harmonics, not an explicit line list) holding a value you set, or one a recalled run or protocol
  put there — never a box's built-in default.

---

## 5a. The open-pore baseline — measure this recording

For the background comparison workspace, editable anchors, discontinuity regions,
independent recording subtraction, and full-resolution exports, follow
[Background correction workflow](BACKGROUND_CORRECTION.md). Custom backgrounds are
inspection/export recipes; the explicit automatic-drift switch controls future classical
detector input. A custom comparison leaves an already enabled automatic stage active and editable.

In the **Preprocess workspace**, choose **Event reference**. This is distinct from signal conditioning
and it is not cosmetic: it is the estimate of `I₀(t)`, the current your pore carries with nothing in
it, and **every depth in the app is measured against it.** It also feeds the detector's threshold, so
it decides where events *start and stop*, not only how deep they are. When high-pass is enabled, the
same estimator settings are applied separately to the localization branch for thresholding and to
the no-high-pass characterization branch for the values written into the event table.

The estimator is a two-pass masked median with two windows you set:

| Control | What it decides | The failure it causes when wrong |
|---|---|---|
| **Rough window** | Pass 1 — **which excursions count as events** and get masked out before the baseline is measured. | It must be several times the longest state you want treated as an event. A rough window shorter than the state it is sitting in *becomes* that state and nothing gets masked. On the −600 mV apo file, the 521 ms partial clog is **15 % masked at 0.5 s and 99.96 % masked at 2.0 s**. |
| **Base window** | Pass 2 — **how fast the baseline may follow the trace.** | It must be shorter than the shortest genuine conductance level dwell, or a gating pore's steps get smoothed *into* the baseline instead of being measured against it. |
| **Decimation** | Derived from the base window, shown but never set by hand. | It is the cost throttle (cost goes as 1/decimation²), not a quality knob. |

### Press "Estimate window settings"

The button probes the **whole channel on the quantitative characterization branch** — the current
filter recipe and low-pass, but with high-pass omitted even when the orange localization preview
includes it. It usually takes a few seconds: measured 2 s on a 3 M-sample recording and 6 s on 9 M
samples, with the button reading "Measuring…" meanwhile. It measures three things from that trace:
a robust noise σ, the distribution of excursion dwells (with short gaps closed, or
the apo file's shallow 521 ms clog fragments into ≤ 26 ms runs and is missed entirely), and whether
the pore is **gating**, plus the mean interval between its conductance steps. It then shows a
**proposal with its evidence**.

The rule's own derivation is at the top; under it is one **`Ranked:`** row per window the probe
actually estimated, and the winner is marked **`— CHOSEN`**. The ranking can and does override the
rule — when it has, the reason line says so in capitals (*"…IS THE RULE'S WINDOW AND NOT WHAT THE
APP OFFERS … the ranking that follows SUPERSEDES it with …"*, naming both windows), so the two
windows above the table are not always the two the app is offering.

**Every candidate is judged on two numbers, and the second one is the important one.** The first is
the *median* share of each state's own depth the tracked baseline follows — the same statistic
Baseline health condemns above 3 %. The second is the **worst single state**: a window whose
baseline followed more than **50 %** of any one state's excursion has *ridden into* that state, and
loses to any window that stays out, whatever the medians say.

The second criterion exists because a median over hundreds of states cannot see one catastrophe. On
the −600 mV apo file at 1 s / 300 ms the median reads **exactly 0.0** while that window's baseline
rides 56 % into a 473 ms state — and on the 521 ms partial clog, that window does not detect the
clog **at all** and invents about thirty shallow events on the collapsed local baseline instead,
with every health check green. Both numbers are printed on every row for that reason: a row showing
only the median would show a shorter, cleaner-looking window losing for no visible reason.

Ties go to the **shorter** window — a longer one tracks slower drift less well, so the app takes the
least smoothing it can get away with. Windows the search never estimated are counted and named, and
the reason line is explicit that a stop rule is not a measurement of them.

It proposes; it does not apply. **"Use proposed windows"** is the confirmation — the app never applies a
measured parameter on its own — and **"Reset automatic windows"** returns the two windows to 0.5 s / 0.1 s
(*Two resets, one thing each*, below).

A proposal the estimator's own health checks condemn is **refused on the first press**, with the
reason: *REFUSED — 2 of the checks in Baseline health CONDEMN the windows proposed above (…)*. The
button then re-arms, reading **"Use proposed windows anyway"**, and a second press takes them. It is a
two-step and not a refusal because the probe is deterministic — re-running it will offer the same
windows — so the only remedies are to widen the windows by hand or to accept them knowingly.

A line under the windows always says where the current numbers came from: *app default (this
recording was not measured)*, *measured on this recording, and confirmed*, *set by hand*, *restored
from the stored analysis*, or — on a recording that **Batch detect** ran with windows measured or
typed for another one — *COPIED from the batch form: set for a DIFFERENT recording — the one
selected when the batch form was filled in — and this recording was never measured*. Batch copies
one form onto every open recording: the
recording the form was filled in for keeps its own source, every other one is stamped `batch`, keeps
the never-measured advisory, and reads that last line here rather than claiming a confirmation
nobody gave. The line travels with the analysis into `provenance` (`baseline_param_source`), so a
stored result records not only which windows measured it but **whether anyone ever looked at this
recording.** A recording too short for the windows you asked for does *not* change it — the source
is still whoever chose the windows, and the never-measured advisory still fires when nobody did —
but a second line appears in amber underneath: *The detection on screen actually ran at rough
80 ms / base 16 ms, not the 500 ms / 100 ms above — CLAMPED to this recording's length…* (the
short-segment case below; the clamp is recorded beside the source, as `baseline_fallback`, never in
place of it). A project written by an older build can still carry that build's stamp for a clamped
run, which reads *restored from an older analysis whose estimator fell back on this trace (legacy
stamp; the windows were not chosen by anyone)* — a fresh run never produces it.

**There is one more reading, and it is the one to look for.** If you accepted a condemned proposal,
the same line adds the other half of the truth in amber: *measured on this recording, and confirmed
— **ACCEPTED OVER 2 FAILED HEALTH CHECKS** (mask_fraction; baseline_intrusion). Depths and dI/I₀
measured with these windows are not certifiable — see Baseline health below.* The reassuring first
half stays, because it is the provenance. The mark is attached to the **window values**, not to the
click: select another recording and come back — which re-seeds the same windows out of the stored
detection — and the mark comes back with them. It ends when the windows themselves move, by a hand
edit, by **Reset automatic windows**, or by a clean re-proposal.

The buttons stay clickable when they cannot act. Click one that is blocked and it tells you the first
real reason — no current channel selected, no sample rate, a probe already running — rather than
sitting greyed and unexplained.

**Two resets, one thing each.** **Reset automatic windows** resets the estimator — its two windows, where
they came from, and the *ACCEPTED OVER* mark — in every mode, and never an open-pore reference you
supplied. Under such a reference (**Known open-pore current** or **Selected open-pore intervals**;
see [Recording-specific open-pore references](OPEN_PORE_REFERENCE.md)) the estimator measures
nothing, so **Estimate window settings** and **Use proposed windows** step aside and a caption beside **Reset automatic windows** quotes the windows it would reset: *Automatic estimator (not in use): 500 ms / 100 ms*.
Pressing it there does not mark the table on screen stale, because those windows did not measure
its depths. **Use automatic reference**, beside the mode combo, is the other reset: it puts the recording
back on **Automatic (existing estimator)** — the chosen mode, the open-pore current, the intervals
and the notes are cleared — and keeps the estimator's windows. With nothing to clear it says so
(*There is no open-pore reference to clear: this recording already uses the Automatic estimator.*)
and changes nothing. Each is one step of Edit ▸ Undo — *"Undo Reset baseline estimator"*, *"Undo
Clear open-pore reference"* (§9b).

### Why no default can be right

Measured on the four reference recordings this estimator was built against, the correct rough window
is **0.03 s** on `ferritin_data3` (a gating pore) and **2.0 s** on `…_0006_Process_-600 mV.abf` (the
521 ms partial clog) — and 2.0 / 0.5 s is exactly what the probe proposes for that second file.

The shipped default of 0.5 s / 0.1 s is a defensible **floor** for a recording nobody has looked at:
on the apo file it holds the median stamped-baseline error to **1.56 pA**, and the fraction of events
whose stamped baseline is more than 10 pA off to **0.97 %**, against the old 10 ms block median's
**80.6 %**. It is also **provably wrong for some pores** — on the gating pore it is **3.3× worse than
the estimator it replaced.**

**And the health checks below will still all read `ok` while that happens.** They catch catastrophe —
a mask that found nothing, a mask that swallowed the recording, a rough pass measuring drift instead
of events, a tracking window too narrow for the states it exists to ignore. A 12 pA
error on a trace whose noise floor is 4.6 pA is an 18 % depth error that looks entirely publishable,
and no check fires on it. That is why the app instead warns about the thing it *can* know for
certain: any table measured at the untouched default carries the warning **"these depths were
measured with the app's DEFAULT open-pore window; this recording was never measured."**

### Baseline health

After a run, the **Baseline health** block reports each check with its measured value and its
expected range, worst first. Two are worth understanding:

- **Mask fraction.** Too low has *two opposite readings* and the check says so: either there really
  are no events (fine), or the estimator has **inverted** — past ~50 % occupancy the mask lands on
  the open pore instead of on the events and the baseline sits at the blockade level. Measured: duty
  0.60 on a −100 pA pore gives a −295 pA baseline, **and the reported depths still look perfect.**
  Compare the baseline against the trace's modal current; the check cannot tell these apart for you.
  Too high means whole regions are being *bridged* rather than masked — shorten the rough window.
- **Overshoot.** The one QC scalar that resists a too-short window. The other three improve
  monotonically as you shrink it, so **never tune on them.**
- **Tracked level vs the recording's own histogram.** The check that exists because none of the
  others can see an *inverted* estimate — the one case where every other row is green and the
  baseline is sitting on the blockade. It does not condemn; it **stops certifying**, and the result
  then carries the standing advisory described in the next subsection.

### The open pore is chosen, not certified

Under the Summary table on the **Detection** tab is an amber block headed **"⚠ About these
numbers"**. It carries every caveat the detection was produced under, and one of them fires on
almost every real recording: **"The open pore here is NOT CERTIFIED, only chosen."**

The block lists each caveat by its **first sentence** (a very long one is cut short and ends in
"…"), so a recording that carries several of them stays readable beside the numbers they qualify.
Press **Show full text** under the block to read every caveat in full (the button then reads **Show
first lines**); hovering the block shows the full text too. The button appears only when something
was cut, and it is not a dismiss button: the block stays up. The saved project and every export carry
the full text either way; only what is on screen is shortened. To copy the caveats in full,
press **Show full text** first.

The estimator's whole rule is that the open pore is the level the pore is at *most of the time*.
Nothing in the health block checks that this is physically the open pore. When the trace holds a
second conductance level for more than **2.5 %** of the recording — which is true of all four
reference apo files, whose second level holds 0.054 / 0.099 / 0.087 / 0.077 — or when the tracked
level holds less than 80 % of the recording, the app says so, names both currents and what share of
the recording each holds, and prints ΔI/I₀ **both ways**: against the tracked baseline and against
the other level. The depth in pA is the same number either way; only the denominator changes. Read
the two. If ΔI/I₀ against the *other* level is the one that matches the pore you know you have, the
estimator has settled on the blockade and every depth in the table is referenced to the wrong
current.

Measured on a synthetic pore blocked 81 % of the time (open 100 pA, blocked 60 pA): the baseline
lands at 60.04 pA, median ΔI/I₀ reads 0.665 against a true 0.400, the events are reported as
*enhancement* — and **all the health checks read `ok`, overshoot included.** At 90 % and 95 %
blocked the same fixture reads the same way. A recording 21 % off-level and a recording 79 % blocked
with its open-pore returns masked are the *same samples*, so nothing in the block can separate them.
This is why the app says the thing it can know rather than pretending to a check it does not have.

The block has no dismiss button, and that is deliberate: the only way to clear it is to remove the
condition — measure the recording, confirm the windows, detect again. **Compare the baseline against
the open-pore current you know for this pore** — the current just after the voltage step, or an
unclogged stretch — and analyse that stretch instead if the two disagree.

A warning here is not a claim that your data is wrong. It is a statement that this particular
question was not answered by any measurement, which is why it fires on ordinary recordings too.

### Short recordings and short segments

If the thing being analysed is **shorter than the base window** — a segment you cut from a trace, a
tiny test export, or an ML window handed to the characteriser — the app cannot run the estimator at
the width you set. At the default 0.1 s base window and 50 kHz, that means anything under **5,000
samples**.

What it does is **fit the same estimator to the length it has**: `rough_s` is clamped to the whole
recording and `base_s` is scaled to keep your own ratio between the two. Nothing is swapped for a
different estimator, and the result says which happened — the provenance carries
`baseline_fallback = windows_clamped_to_recording`, and the run carries a warning saying a shorter
segment is a worse measurement. The Event reference form keeps its *These values* line as it was
(the clamp chooses no window for you, so the source — and the never-measured advisory, if that is
the source — stand) and adds the amber *actually ran at… CLAMPED* line under it, quoting the widths
it used beside the ones the form asks for. Measured on a synthetic trace with a known −35 pA baseline and a
known 20 ms, 88 pA blockade: at 3,072 samples the clamped estimator reports **1.02×** the true
depth. From about **2,000 samples up** it reproduces the whole-recording answer to within a few
percent; below that it degrades, and that is real, not hidden — the same reason a rough window has
to be several times the longest state you want masked applies to a segment that is only a few
events long.

**So the practical rule: do not cut a segment down to a handful of events and expect the depths to
match the parent recording's.** Cut it wide, or measure on the parent. If you must work on a very
short segment, read the warning the baseline block posts and compare its `baseline_pA` against the
parent's.

> **Historical comparison:** an older build substituted a10ms block median and severely
> understated depth on this fixture. That is not a description of the current installed build.
> Use **Help → About NanoScope…** to identify the executable you are actually running.

---

## 6. Event detection

### Noise thresholds when noise changes over time

In the Inspector's **Detect** tab, choose **Schmitt**, open **More settings** and review **Noise estimate**:

1. **Automatic (recommended)** preserves the global threshold calculation when noise is
   stationary and switches to local thresholds when strong noise variation is measured.
2. **Local** requests thresholds that follow the local noise estimate. **Noise window** is
   displayed in milliseconds; the initial value is **250 ms**. Near changes in noise,
   conservative thresholds extend into neighboring windows and may hide nearby weak events.
3. **Global** uses one noise estimate for the recording. Older detections restore this policy
   so restoring their settings does not silently change the noise-policy selection.
4. Set **Start threshold** and **End threshold**, then run detection. Review the result advisories,
   especially when a recording is too short to estimate local noise reliably.
5. Enable **View → Show detection thresholds** to inspect the levels used by the stored run.
   Local results have varying threshold tracks. Their exported provenance records the requested
   and effective noise policy, window, algorithm revision and bounded noise profile.

Local thresholds retain the global noise floor and raise the thresholds in noisier regions.
They do not promise improved sensitivity in quiet intervals. Noise bursts shorter than the
effective estimation window may remain unresolved. Review the actual window and guard interval
in the result advisories; the final window can be longer than the requested value.

A local detection threshold is separate from the event table's **SNR**, whose denominator
remains the whole-recording measurement noise for comparison with existing tables. Local
thresholds do not define one common depth truncation floor for distribution fitting. Review
noise-only controls, recovery of known signals, and raw traces; automatic detection does not
establish that an event is a molecule. The policy applies to Schmitt detection; CUSUM and ML
retain their own documented inference settings.


**Detect ▸ Run detection** (Ctrl+D). It runs the detector chosen in the **Detect** tab, as the button at the foot of the page does. Two of them work on the filtered trace.
**Schmitt** is a two-threshold trigger: an event is a run where the signal stays beyond
`baseline ± k_out·σ`, kept only if it also passes `baseline ± k_in·σ`, so it starts and ends at
the `k_out` crossings; σ is the **MAD** noise estimate. **CUSUM** accumulates one-sided evidence
sample by sample and reports an estimated changepoint when that evidence crosses `h`. Both operate
over the whole current channel and return the same event-table schema.

Polarity (blockade vs enhancement) is **measured from the data**, not assumed. With **Direction** on
*Automatic* a run reads, before any event is found, which way the current leaves the level it is
on most of the time. Brief excursions (up to about 30 ms) and longer ones are read apart. Where neither
kind says it clearly, the detector measures the direction over the baseline, and the baseline is built
once more if it was built for the other one, as a run with that direction set builds it.

On test recordings nearly all long blockades and drifting pores were read the right way round, and most
gating ones. Two kinds can still be read the wrong way, so check the direction and set **Direction**
there: blockades longer than about 50 ms with many brief spikes the other way between them, and
blockades all of one length that fill about 40 % of the time, where the open level wanders or their
edges are slow.

**Some recordings read as well one way as the other. There Detect stops and says what to set**, for
example:

> The direction of the events cannot be measured on this recording: for 21 % of the time the current is
> further from zero than the level it is on most of the time. Set Direction, on the Detect tab, to
> Down if the events are blockades, or to Up if they raise the current. If the pore is blocked
> most of the time, also choose Known open-pore current under Edit baseline… on the Signal tab and
> enter that current in pA: without it most events are missed.

It asks in two cases:

- The current is further from zero than its commonest level, in events or in steps of the open pore, for
  more than about a quarter of the time, or, where those stretches last longer than about 50 ms, for more
  than about a tenth of it.
- The commonest level lies on zero, as on a trace whose baseline was taken away, and the current spends
  nearly half of its time on each of two levels, or long excursions run one way and brief ones within them
  the other.

Set **Direction** once and run again.

**A pore that is in its events for more than half of the time also needs its open-pore current**
(**Event reference ▸ Known open-pore current**, §5a). The automatic baseline settles on the level the
pore is on most of the time. On test recordings blocked for 55 to 85 % of the time the right direction
alone then found less than a third of the events on average, and with the current given four fifths or
more. With that current *Automatic* also reads the direction by itself.

What it cannot tell: below those limits a pore that is blocked most of the time and opens now and then
reads as an open one whose events raise the current, and events that raise the current for half of the
time or more read as blockades. Give the open-pore current there too. Long events that raise the current
and flicker back for a moment inside read as brief blockades: set **Direction**. With the direction set
alone the Summary can say on such recordings that the recording measures the other direction; that is
expected there.

Blockades of about 300 ms and longer, or of about 100 ms and longer that fill 40 % of the time or more,
also need longer baseline windows than the 0.5 s / 0.1 s the app starts with: a baseline that follows them
finds only their edges, or nothing, with the direction right. Press **Estimate window settings** (§5a)
first; it reads the direction the same way.

On a recording digitised so coarsely that more than half of its samples sit on one value, both readings
can be wrong together: where the baseline leaves that value, the run stops and asks. For a pore that is
open most of the time, enable **Low-pass** on the **Signal** tab. For one that is blocked most of the
time, set **Direction**, and enable **Low-pass** too only if the run then finds no noise to measure.

In an Automatic run
with high-pass enabled, the no-high-pass characterization branch owns the physical polarity decision. If
the high-pass branch votes for the opposite direction because its step response rings, NanoScope discards
that first candidate pass and repeats localization once with the physical direction.

That `baseline` is the open-pore estimator from **§5a**, so it affects where events *begin and end*,
not only how deep they are — which is why §5a comes before this section. With high-pass on, the
threshold uses the localization branch's baseline/noise while the row's baseline, depth,
fractional depth, mean/max deviation and SNR use the independently measured no-high-pass branch.
The candidate boundaries are deliberately retained, so start/end, dwell and rise/fall remain
high-pass-dependent; ECD is integrated from the no-high-pass samples but over those same inherited
limits. If you have not pressed
**"Estimate window settings"** yet, do that first; a re-detection afterwards is one Ctrl/⌘Z away from
being undone (§9b), but a dwell time measured against the wrong baseline is not recoverable by any
later step.

Detection is enabled only on a **current channel with a known sample rate**; otherwise the button is
greyed with an honest reason (e.g. a legacy TDMS file has no rate → dwell would be undefined).

### Parameters (Detection controls)

| Parameter | Effect | To reduce over-detection |
|---|---|---|
| **Detector** | **Schmitt** uses threshold crossings; **CUSUM** accumulates evidence and estimates a changepoint. | Start with Schmitt for the familiar, fast threshold detector; try CUSUM for shallow persistent events. CUSUM also fires on correlated noise (see **CUSUM h**), so read its opposite-direction count after every run. |
| **Start threshold** (Schmitt, × noise) | Level a run must reach to count as an event. The primary Schmitt knob. | Raise it (5 → 6, 7). |
| **End threshold** (Schmitt, × noise) | Level where an event *starts and ends*; always below the start threshold (hysteresis). | Keep well below the start threshold (default 2.0). |
| **CUSUM k** (drift, in σ) | Minimum sustained deviation that can accumulate evidence. | Raise it to ignore shallow noise; lower it to reach shallow events. |
| **CUSUM h** (threshold, in σ·samples) | Accumulated evidence required to fire; larger values trade sensitivity for delay. The reported onset is the estimated changepoint, not the crossing sample. `h` assumes the samples are independent. A low-pass filter or 1/f noise makes neighbouring samples move together, so evidence builds up on noise alone and CUSUM fires more often than `h` suggests. | Raise it to require more sustained evidence. Every CUSUM run reports its **opposite-direction count** (below), which shows how often noise is firing at these settings when High-pass is off. |
| **Min dwell** | Events shorter than this are dropped. | Raise it to kill brief noise blips. |
| **Max dwell** | Events longer than this are flagged (kept, not accepted). | Set to exclude clogs/wander. |
| **Merge gap** | Events closer than this are merged into one, transitively along a chain. In **milliseconds** (0–1000 ms; `0` = off, and this is the one merge control where 0 really does mean off). A run whose merged span would be mostly open pore is **refused** rather than merged — see *Merging fragmented events* below. | Raise to combine fragmented events. |
| **Low-pass cutoff** | Smooths before detection. For **Schmitt** this removes brief noise crossings. For **CUSUM** it raises the noise firings, because smoothed samples are no longer independent (see **CUSUM h**). | Schmitt: enable / lower to suppress noise crossings. CUSUM: a low-pass does not reduce over-detection; raise `h` or `k`. |
| **Direction** | **Automatic** / **Down** / **Up**, the direction on the trace as drawn; whether that is a blockade or an enhancement depends on the sign of the open-pore current (on a negative baseline a blockade goes up). Under it, a **Found** line reports what the last detection actually found — *down (18 down, 0 up)*, with the confidence in its tooltip, or *not yet measured* on a recording nothing has been run on. A forced direction that goes against a direction the detector measures decisively is called out in the Summary's advisories, in one sentence that names the setting, unless the recording's own excursions agree with it or leave the direction open. | Leave on auto and set it where a run asks for it (above); read the **Found** line before forcing it. A wrong direction raises no error: brief events are then missing, and where blockades last about 50 ms or longer, short pieces of the open current beside them are listed instead. |

After a run the **Summary** shows counts and rates, the event table fills, and events appear as a
single batched **span overlay** on the current pane. The Summary also gives the **median SNR** of
the accepted events and the **noise RMS** that the table's SNR column is divided by: the median
moves when you accept or reject events, the noise RMS belongs to the detection and does not. A
Reconciled table stores no noise RMS of its own, so that row reads *per source table*.

**Detect ●** means the form differs from the run that made the Schmitt or CUSUM table on screen
(the same verdict as the table's **⚠ Settings changed** / **⚠ Chain changed** chip); Detect runs
it. With no table, an ML or Manual table, or Detect greyed out, it reads **Detect**.
**Ctrl/⌘+Return** anywhere in the Signal or Detect tab commits the field you are typing in
and presses the run button of the detector chosen in the Detect tab, the same click with the same
questions; in the Manual tab it does nothing. In the Preprocess workspace it always runs Schmitt or
CUSUM, the detectors its filters are for.

### CUSUM's opposite-direction count

Every CUSUM run also counts what the same settings find in the **opposite direction**: the same
baseline, σ, `k`, `h`, merge gap, minimum dwell and exclusions, applied to the signal with its sign
flipped. If your events run one way only, whatever is found the other way is noise, and noise fires
at a similar rate in the event direction. Schmitt runs have no such count.

When the count away from detected events is at least 5 and at least 10% of what the run found in
the event direction, the Summary's **⚠ About these numbers** block includes this sentence. The
numbers here are from a 60 s apo-ferritin recording at 50 kHz, with a 5 kHz Bessel low-pass and
the default `k` 0.75 and `h` 28:

> 810 opposite-direction detection(s) against 707 in the event direction. CUSUM fires that often
> where no events are expected, so unless events really run both ways many of the shallow rows here
> may be noise. Raise h or k and re-run.

If the run found nothing in the event direction, the sentence is instead:

> *N* opposite-direction detection(s) and none in the event direction: check the Direction setting.
> If it is right, noise alone is firing CUSUM at these settings.

If the count is at least three times what the run found in the event direction, the sentence
points at the direction too, because with the wrong **Direction** set the real events are the ones
in the opposite direction:

> *N* opposite-direction detection(s) against *M* in the event direction: check the Direction
> setting. If it is right, noise alone is firing CUSUM at these settings.

The sentence is also raised when the count away from detected events is too small for the rule
above, but the count before the 2 ms rule (below) is at least 5 and at least half of what the run
found in the event direction. That happens at a very low `h`, where the rows are so dense that
almost nothing is away from one. The number shown is then the count before the 2 ms rule.

**With High-pass on (§5), the count is not a noise estimate.** On the high-passed trace the far
edge of each real event also fires in the opposite direction, so a clean recording whose events
run one way still gets a large count. A run with High-pass on never gets the sentences above.
When its count is large enough to raise one, it gets this instead:

> *N* opposite-direction detection(s) with High-pass on. The far edge of each event also fires in
> the opposite direction there, so this count is not a noise estimate; turn High-pass off to check
> for noise firings.

**The remedy is a larger `h` (or `k`).** Raise it and detect again until the count falls away. On
that recording the strong events stayed while the shallow rows and the opposite-direction count
fell together:

| `h` | Rows | Rows at or above 5σ | Opposite-direction detections |
|---|---|---|---|
| 28 (default) | 707 | 239 | 810 |
| 56 | 422 | 239 | 283 |
| 112 | 296 | 239 | 78 |
| 224 | 259 | 240 | 17 |
| 448 | 250 | 241 | 2 |

**Low-pass filtering and 1/f noise both raise CUSUM's noise firings**, because both make
neighbouring samples move together. Turning the low-pass off does not cure it: the same recording
at the default `h` then still gave 371 rows with 180 opposite-direction detections, and it took
`h` 112 to bring that to 255 rows with 8. On a synthetic trace with no events in it (20 s at
50 kHz, 30% 1/f noise, default `k` and `h`), CUSUM returned 27 rows with 22 opposite-direction
detections unfiltered and 509 with 458 behind a 5 kHz Bessel low-pass; raising `h` to 224 on the
filtered trace left 21 with 20. White noise gave no rows unfiltered and 25 with the low-pass.

How to read it:

- **It is an estimate, not a false-positive rate.** It removes and flags no rows. The two
  directions are not measured alike: the baseline masks only event-side excursions, a baseline
  offset favours one direction, and a noise firing next to a real event merges into it while an
  opposite one cannot.
- **It is an upper bound when events really run both ways.** Real events in the opposite direction
  are counted too.
- **It is counted away from detected events.** A detection within 2 ms of a detected event is left
  out of the advisory's number, because filter overshoot sits there; the one exception is the
  very low `h` case above. With High-pass on, the rule does not remove the far edge of an event
  longer than about 2 ms, which is why that count is not a noise estimate.
- **Both numbers are fixed at detection time.** The second number is what that run found in the
  event direction. Merging, hand edits and Re-measure change neither, so it can differ from the
  table's current row count. The run's record keeps them as `n_opposite_isolated` and
  `n_opposite_reference`, with `n_opposite_events` (the count before the 2 ms rule) and
  `opposite_guard_s`.
- A table detected by an older build has no count and no advisory until you run Detect again.
- **A CUSUM Batch detect counts the recordings that raised it.** Its status-bar summary says how
  many did (see *Batch detect* below); the advisory itself is in each recording's Summary.

### Seeing the thresholds on the trace

**View ▸ Show detection thresholds** (off by default) draws, for the event table on screen, the
levels its detector compared the signal with:

- **Schmitt:** the **enter** level (dashed amber) and the **exit** level (dotted amber). An event
  is a run where the signal stays beyond the exit level, and it counts only if it also reaches the
  enter level, so a span starts and ends where the signal crosses the dotted line, a little before
  it reaches the dashed one.
- **CUSUM:** the **drift** level `k·σ` (dash-dot amber). Evidence builds up while the signal is
  beyond it; an event is called when that evidence reaches `h`, which is an amount of evidence
  (σ·samples), not a current, so `h` has no line.

They are **tracks, not flat lines**. The detector measures each deviation against its moving
open-pore baseline (§5a), so the enter level is that baseline plus start threshold × σ in the event direction
(the exit level likewise with `k_out·σ`), and both follow every sag of the open pore. The track is
rebuilt from the table's own record (its conditioning chain, low-pass, estimator and polarity, not
the form's current settings) and checked against the noise σ and median baseline the run stamped;
if the rebuild does not land on them, nothing is drawn. The levels apply to the signal the detector
compared: with a low-pass on, the raw trace is noisier than that signal, so raw noise can cross a
line the detector's signal did not. In the baseline-subtracted view the tracks move with the
trace. Drawing them changes no number, no table and not your zoom. The status bar says what is
drawn, and hovering the menu item repeats it.

Nothing is drawn, and the status bar says why, when the lines would not be true of this trace:

- the table is **stale** (the calibration or the sample rate changed since it ran): re-run it;
- the table's depths were **re-measured** against another estimator (§9a), so the baseline its
  thresholds were set against is no longer recorded;
- **high-pass**, **baseline-drift removal** or **Normalize** was in the chain. The thresholds then
  acted on a signal that is not at the trace's level (with high-pass, the localization branch of
  §5 sits near zero), so a line on the raw trace would mark crossings the detector never saw;
- an **ML** table (the model scores windows; it compares no current level), a **Manual** table, or
  a **reconciled** table (several detectors, no single threshold);
- a table that does not record which estimator set its thresholds (older than that record).

### Merging fragmented events

A noisy or multi-level translocation that briefly recrosses `k_out` is reported as several adjacent
rows, each with a fraction of the true dwell. **Merge sub-events** — shown above the event table
when you press **Merge…** in the Results panel's toolbar — stitches them back together *after*
detection, so you do not have to re-tune thresholds and lose the genuinely short events:

- **Window** — the merge window in **milliseconds** (0.01–100 ms, default 0.15 ms). Two events merge
  when `next.start − current.end ≤ window`, transitively along a chain. There is no `0` here: the
  minimum is 0.01 ms, which still stitches fragments that touch exactly. (`0` on the Detect tab's
  **Merge gap** *does* mean off — merging is an optional step inside a detection run; here the button
  beside the field only ever means merge.)
- **Merge all** — every run of fragments in the whole detection, in one click, with the before/after
  counts in the status bar. On a large table it runs in the background with a Cancel.
- **Merge events in selection** — every event overlapping the on-trace Measure selection becomes one,
  whatever the gap. An explicit drag overrides the *window*.
- **Merge with next** in the event inspector does the same for one event and its successor.

Merged events are **re-characterized** over the new span, not concatenated, so depth, dwell, ECD and
SNR are real measurements of the whole passage. A table whose gain, offset or sample rate has changed
since it was measured therefore takes no merge (§9a). A merge is reversed by **Edit ▸ Undo (Ctrl+Z)**,
which restores the exact table including your curation — **never** by re-running detection, which
replaces the whole table and takes every accept/reject with it.

> **A merge can be refused, and "nothing merged" is not "nothing to merge".** The gap rule is
> transitive and has no brake, so a window wider than the spacing between genuinely separate events
> chains them all into one row: 40 isolated 0.4 ms / 300 pA events spaced 8 ms apart, merged at a
> 10 ms window, became **one** event of dwell 312.40 ms and depth 0.70 pA — accepted, with a blank
> flag, because the depth is a median over a span that is 96% open pore. So every run the window
> proposes is asked a second question: what fraction of the merged span do its fragments actually
> cover? A genuinely shattered event is over 90% occupied; below **50%** the open pore is the
> majority of the row, and the run is left as separate events and reported as a refusal —
> *"Nothing merged: N run(s) within X ms are mostly open pore between their events…"*, or, alongside
> a partial merge, *"…N further run(s) were left alone."* Read that as *this window is too wide for
> this recording*, not as *the merge is broken*. The check applies on `Merge all`, on a region merge,
> on `Merge with next`, and inside detection's own `Merge gap`.

### Threshold sweep & controls

Next to **Detect** are three validation studies. They do not all follow the detector you have
selected. A fourth button, **Suggest settings…**, is not a study: it makes its own measurements of
the same two kinds (false events on noise, planted events found) to propose thresholds, and it is
described after the three (below).

| Study | Detector it runs | With CUSUM selected |
|---|---|---|
| **Sweep threshold…** | Schmitt only (it sweeps the start threshold) | Disabled |
| **Null control…** | The selected detector, Schmitt or CUSUM | Runs CUSUM (needs High-pass off) |
| **Recovery map…** | Schmitt only | Disabled |
| **Suggest settings…** | The selected detector, Schmitt or CUSUM (needs High-pass off for either) | Runs CUSUM |

With CUSUM selected, the note under the four buttons says *"Sweep threshold and Recovery map work
with Schmitt only. Null control runs CUSUM."* and the tooltip of each of the three studies names
its detector. There is no CUSUM sweep or CUSUM
recovery map yet. To see how CUSUM's noise firings change with `h`, re-run Detect and read the
opposite-direction count (above), or let **Suggest settings…** find the `k` and `h` that keep the
firings under a limit (it shows the count for the settings in the form and for the suggested ones,
not for every `h`).

Null control and Recovery map keep their result for the recording and channel they ran on, and
each result belongs to the detector it was measured with:

- The Null control readout is shown only while a table from its detector is on screen, or, with no
  table yet, while that detector is selected. Otherwise the readout says what is on file and where
  it shows, for example *"false-positive rate: measured for CUSUM (k 0.75, h 28, low-pass 5 kHz,
  events down); shown with a CUSUM table."* It says *"false-positive rate: not measured (run Null
  control)"* only when nothing is on file for this recording and channel. The recovery map is used only under a
  Schmitt table (below).
- A Null control that finishes while another detector's table is on screen is kept, not shown. The
  status bar then says, for a CUSUM run, *"Null control finished for CUSUM; it is shown with a
  CUSUM table."* and the readout changes to the *measured for …* line.
- There is one Null control result per recording and channel, so a CUSUM run of it replaces a
  Schmitt one.
- Re-running Detect or changing a setting clears neither. The Null control readout names the
  thresholds it was measured at; compare them with the table's.
- **Study results are not saved in the project.** After you reopen a project, run the study again.

The three studies look for events the way **Detect** does: in the one **Direction** is set to, or on
*Automatic* in the one a Schmitt Detect run with the same form measures (a CUSUM Null control: a
CUSUM run). Where that run would stop and ask for the direction, the study stops with the same question.
Each says which way it looked: *"Direction: events down, as Detect measures it on this recording."*, or
*"… set by Direction."* (in the sweep's dialog, and in the tooltips of the Null control readout and of
**use measured efficiency**).

- **Sweep threshold…** — re-runs **Schmitt** detection across a range of start thresholds and shows how the
  event count varies, so you can pick a value on the stable plateau rather than guessing. The
  dialog is titled *Threshold sweep (Schmitt)*.
- **Null control…** — the false-positive question. **Read all of this before you quote a number
  from it,** because what it prints has changed and older numbers are not salvageable.

  It works by removing your detected events, building an **AAFT surrogate** of what is left (same
  spectrum, phases randomised, so it should contain no events at all), and running the selected
  detector over it. Anything found is by construction a false positive — *if* the surrogate really
  is the same noise. With CUSUM selected it runs CUSUM the way a Detect run does: with the form's
  CUSUM settings and the Baseline panel's settings and, with polarity on auto, in the direction the
  detector measures on the real run.

  **With CUSUM selected, Null control needs High-pass off.** With High-pass on (§5) the far edge
  of each event also fires in the opposite direction, so the control's opposite-direction count
  would not be a noise estimate, and on auto polarity the control could run in the wrong
  direction. Nothing is started, and the status bar says:

  > Null control with CUSUM needs High-pass off: with it on, the far edge of each event also fires
  > in the opposite direction. Turn High-pass off and run it again.

  This holds with polarity on auto and with an override. The Schmitt control runs as before.
  Null control measures Schmitt and CUSUM only: a request for any other detector is refused with
  *"Null control works with the Schmitt and CUSUM detectors only."*

  **On real nanopore recordings it is not.** Phase randomisation is a valid null only for a trace
  that is a stationary spectrum plus Gaussian noise, and a real pore is neither: it drifts, and its
  noise is heavy-tailed (event-free kurtosis ≈ 10–11 against 3.0 for Gaussian). The surrogate comes
  back with **more power than the original in every band** — by up to 2.2× on the apo file, 6.4× and
  14.2× on the other two — and the detector duly finds **30–70× more events in it than in the very
  noise it was built from.** The reported rate saturated at **100 %** on a recording with 315
  plainly real events. Fixing the spectrum does not fix it: an IAAFT implementation that drives the
  worst band's error from +0.78 to +0.009 in log makes the count *worse*. The dominant term is the
  open-pore drift, and a surrogate that is a genuine null of a real nanopore recording is a research
  question, not a patch.

  **So the control now checks its own premise and refuses to publish a rate it cannot stand
  behind.** Where it used to print a percentage, the Statistics readout says (the count is your
  recording's; 31 is the apo file's):

  > Schmitt (start 5, end 2, events down): false-positive rate **NOT estimated** — 31 detection(s) on
  > this recording's own event-free noise (a lower bound, measured with no surrogate).

  with the reason as a tooltip. The readout starts with the detector and the settings the control
  ran with, and the direction it looked in: *Schmitt (start 5, end 2, events down)* here. A CUSUM
  label also names the low-pass, because the low-pass changes how often CUSUM fires on noise:
  *CUSUM (k 0.75, h 28, low-pass 5 kHz, events down)* or
  *CUSUM (k 0.75, h 28, no low-pass, events down)*. **`n_event_free` is the number to quote for Schmitt.** It
  is the same detector run on your own trace with its events excised and no surrogate anywhere —
  a real, conservative **lower bound** on your false positives.
  The **Sweep** dialog stops labelling the surrogate curve "false +" when it is not a null, too (on
  the apo file that curve sits ~88× *above* the real one).

  **But it is one draw from a wide distribution, not a count.** The excised stretches are refilled
  by drawing from your recording's own quiet noise, and that draw moves. Measured before the run was
  seeded: four identical calls on the −600 mV apo recording, same slice, same detector settings,
  gave **52 / 55 / 66 / 52** event-free detections against a `n_real` of 409 that did not move at
  all; a second harness on the same file gave 21 and 42 where an earlier run had given 34.
  **`n_real` was always deterministic; `n_event_free` was not.**

  It is now **seeded from the recording's own bytes and the settings being measured**, so pressing
  the button again reproduces the same integer, and the seed is stamped into the result and reported
  under Statistics: *seed = 1722390092 — pressing "Null control…" again on this recording with these
  settings reproduces these counts exactly.* Seeding it off the bytes rather than off the path
  matters: the same recording copied to three names used to produce three different "reproducible"
  numbers. That makes the count **citable, not meaningful.** Quote it as a lower bound, and do not
  read a change in it as a change in the pore.

  **Under CUSUM the readout leads with the opposite-direction count, and that is the number to
  read.** The three counts are your recording's:

  > CUSUM (k 0.75, h 28, low-pass 5 kHz, events down): *N* opposite-direction detection(s) against
  > *M* on the recording. *F* on its event-free noise, a weak lower bound for CUSUM.

  *M* is what the control's own CUSUM run detected on the recording and *N* is that run's
  opposite-direction count (above), with its caveats. *F* is `n_event_free`. For CUSUM it is a
  weak lower bound: the stretches cut out around its detections include its own noise firings, so
  much of what the control is meant to count has already been removed. An *Estimated
  false-positive rate: …* sentence follows on the same line only when a surrogate rate was
  estimated.

  > **Any FDR percentage produced by a build older than this one should be discarded, not
  > rescaled** — including anything already written into a draft. There is no factor that converts
  > it, because the number it came from had no meaning.
- **Recovery map…** — a detection-efficiency map used to correct dwell fits for missed short events.
  It injects events, in the direction the recording's own events run, and counts how many the
  **Schmitt** detector recovers, so the map describes Schmitt only. It needs **High-pass** off, and says
  *"Recovery map needs High-pass off: the events it plants are fractions of the open-pore current, which
  High-pass removes. Turn High-pass off and run it again."*
  **use measured efficiency** under Fits is available only once a map exists and
  while a Schmitt table is on screen, and a fit of any other table never uses the map. Under
  another table (CUSUM, ML, Manual or Reconciled) the box is greyed and its tooltip says *"This
  recording's recovery map was measured with Schmitt, so it is not used for this table."* The box
  keeps its tick while it is greyed, so your choice is back when you return to the Schmitt table.
  A map that finishes while the table on screen is not a Schmitt table is kept, and the status bar
  says *"Recovery map finished for Schmitt; it is used for fits of a Schmitt table."*

#### Suggest settings…

**Suggest settings…** answers *which thresholds should I use on this recording?* You name how many
false events per minute you can live with; it measures this recording's own noise and proposes the
**most sensitive** settings it tried that stay at or under that limit, with the evidence beside
them. For Schmitt that is the lowest **Start threshold** of a fixed ladder (2 to 8 sigma, and the
form's own value), with **End threshold** keeping the form's End-to-Start ratio (never under
0.1 sigma, and at least 0.1 sigma below Start) and the **Merge gap** raised only when long planted
events come back in pieces. For CUSUM it is, of the pairs with the
smallest **Threshold (h)** that meets the limit at each **Drift (k)**, the pair that finds the most
planted events (within one point, the pair nearest the form's). **Nothing is detected at any point,
and nothing in the form changes until you press Use these values.** It runs the detector the box
names, **Schmitt** or **CUSUM**, with everything on the Signal and Detect tabs and the
Baseline panel's settings, as Detect would; it needs **High-pass** off (below). Like the studies it
follows the same run gate as **Null control…**.

Pressing it opens a window titled *Suggest settings — Schmitt* or *Suggest settings — CUSUM*, for
the selected recording and channel, with two inputs and a **Measure** button:

- **False events allowed** — per minute, from 0.01 to 600, **1** to start with. It is a limit on
  false events per minute of this recording's own noise, not a share of your events.
- **Shortest event to keep** — in milliseconds, starting at the form's **Min dwell** and following
  it until you type here. It is the **Min dwell** every candidate setting is measured with, and the
  shortest dwell the planted-event table tests (two samples at least, so 0.04 ms at 50 kHz). The
  settings now in the form are measured with the
  form's own **Min dwell**. When the two differ, **Min dwell** is one of the suggested settings
  (the form's value now, this one suggested) and is written with the others when you use the
  values; for CUSUM the **Min dwell** row is always there.

**Measure** runs in the background like the studies: progress with a message and **Cancel** in the
status bar, the window saying *Measuring…* with Measure greyed out. It can take a minute or more: a
lower limit (more of the recording is measured, about eight minutes at most), a higher sample rate
or a busy machine makes it longer. A second Measure while one runs is refused. Cancelling,
another analysis taking over, or a failure leaves the window usable and says so; nothing was
changed. Closing the window does not stop a measurement: when it finishes the status bar says
*"Suggest settings has finished. Open Suggest settings… to read it."* and the result is waiting at
the next opening.

When it finishes the window shows, from the top:

1. **One sentence** with what is suggested and the evidence, for example *"Suggested for this
   recording: Start 4.5 sigma, End 1.8 sigma, Merge gap 0.2 ms. Measured on 4.0 min of this
   recording's own noise: 0 false events (under 0.75 per minute at 95 %), against 7.8 per minute
   with the settings now in the form."* When the settings in the form already meet the limit and
   nothing more sensitive does, it says so and that nothing was changed. When no setting reached
   the limit, it says that and suggests the strictest one it tried.
2. **Settings** — a table *Setting | Now | Suggested*, only the settings this detector's suggestion
   covers (Schmitt: **Start threshold**, **End threshold**, **Merge gap**; CUSUM: **Drift (k)**,
   **Threshold (h)**, **Min dwell**; and for Schmitt a **Min dwell** row when **Shortest event to
   keep** is not the form's **Min dwell**), each row marked *changed* or *same* in words.
3. **False events per minute (opposite direction)** — *Now* and *Suggested*, each with the count, the
   minutes of the recording it was counted on, the rate and its 95 % upper bound. *Now* is the form
   exactly as it is, **Min dwell** included. Few events make a wide bound; read the bound, not only
   the rate. The two rows can be counted on different amounts of the recording: a count stops once
   it is past what decides it.
4. **Planted events found** — rows are depths, in sigma and in the channel's own units (with
   **Normalize** on, on its scale), columns are
   dwell times in ms, and each cell is the share found *with the settings now in the form → with
   the suggested settings*, in percent. A planted event counts as found when a row that Detect
   would accept overlaps it, so with **Max dwell** set the dwells beyond it read as not found.
   Under it, the share of the planted events of 5 ms or longer that were found and came back in
   more than one piece, now and suggested.
5. **Notes** — whole sentences, one per bullet. Three are always there: which way the events were
   taken to run and who said so (*"Events were taken to go down, as the detector measured on this
   recording."*, or *"… as the Direction setting says."*; when no events stood out to measure it
   with, the note says that and which direction was assumed), how the false events were counted,
   and that the planted events are rectangular steps. The others appear when they apply: the limit
   was not reached, the settings in the form already meet it, or the sensitive end of the ladder
   already meets it (Schmitt: the lowest **Start**; CUSUM: the lowest **Threshold (h)** at the
   suggested **Drift (k)**); the recording is shorter than the limit needs (with the rate that
   could still be there when no false event is seen), the time left out beside deep events leaves
   fewer minutes counted than the limit needs, or the limit needs more than the minutes measured;
   the **Merge gap** was raised, and, when the larger gap would join 2 % or more of the recording's
   own events, how many; the noise level differs between stretches of the recording; long events
   still split (for Schmitt a low-pass or a larger **Merge gap** would reduce it, for CUSUM a
   larger **Merge gap**; this tool never changes the Preprocess chain or CUSUM's **Merge gap**); a
   low-pass made CUSUM's drift rise; **Baseline drift** uses the Savitzky-Golay baseline (below).

**How the false events are counted.** In the direction **opposite** to the events, on the recording
itself. Events run one way and noise does not care which, so whatever a setting finds on the far
side of the baseline is its noise firings, on this recording's real spectrum, baseline and noise
level. Two consequences: real events in the opposite direction count as false events, so a
recording with events both ways gets a stricter suggestion than it needs (never a looser one); and
noise that is not symmetric is miscounted: spikes on the events' side are missed (the suggestion is
then looser than your limit), spikes on the other side are counted (stricter). With **Direction** on
*Automatic* the selected detector measures the direction once, at the settings in the form, on
the noise it is about to count on (about four minutes of the recording: pieces are added until four
minutes are reached), and every later run holds
it. The count needs about four events' worth of
noise at your limit: about four minutes for 1 per minute, and about eight at most. It is taken in
whole pieces of at most a minute spread over the recording, so it can run up to one piece over. A
shorter recording is counted on what it has, and nothing is added to
lengthen it: the bound is wider, and a note gives the minutes measured and the rate that could
still be there.

**What is left out of the count.** A detection within 2 ms of one of the recording's deepest
events, the ones the strictest setting on the ladder finds. Beside a deep event a Butterworth
low-pass or the Savitzky-Golay smoother makes the trace overshoot the baseline, and that overshoot
belongs to the event, not to the noise; counted, it can put the limit out of reach. The counting
note gives the share of the recording this covered, or says that the strictest setting finds no
events and nothing was left out. Two stages are not covered by it. **High-pass** is refused
(below). And with **Baseline drift** on *Savitzky-Golay baseline (subtract)* the result carries
this note: *"Baseline drift is set to “Savitzky-Golay baseline (subtract)”. Beside a deep, long
event that method leaves the trace on the far side of the baseline for as long as its window, well
beyond the 2 ms left out around each deep event, and what was found there was counted as false
events. The suggestion may therefore be stricter than this recording needs; the other Baseline
drift methods did not do this in tests on synthetic recordings."*

The false events are counted stretch by stretch (pieces of at most a minute), each against its own
noise level. When that level differs between stretches by more than a fifth, a note says so: a
Detect run uses one level for the whole recording and will then fire more on the noisier stretches
than was counted.

The count is for **this recording as it is**. The thresholds are multiples of the recording's noise
level, and that level is measured with the events in it, so the same multiple is a higher threshold
in the channel's units on a recording crowded with events than on a quiet one. Measure the
recording you are going to detect on, or a typical one, rather than carrying settings from a very
busy recording to a sparse one.

> **Read the planted-event table for what it is.** Rectangular events are planted into this
> recording's own noise, in the direction its events run, after the Preprocess stages and before
> the detector's low-pass, so a low-pass that is on rounds them as it rounds real events. They have
> not been
> through the amplifier's own filter or the other Preprocess stages (a median or a smoother, say),
> so they are sharper than real events, and events near or below the recording's own rise time are
> found more often there than they would be in reality. The notes say so every time. The planted
> events also sit far apart, so the table cannot show what a larger **Merge gap** does to real
> events that sit close together; that is counted on the recording's own events and said in a note
> when it is 2 % of them or more. The false-event count is the measurement; the planted-event
> table is a guide to what else the setting costs you.
>
> **The first column sits at Shortest event to keep** (two samples at least), which is the **Min
> dwell** the suggested settings are measured with, and an event the detector measures even one
> sample short of it is dropped. With CUSUM that column reads under 100 % even for deep events:
> CUSUM fixes an event's level from its first few samples, and when that level comes out too deep
> it places the end of the event early (a property of the detector, not of this tool). In a test
> on synthetic events of exactly 1 ms and 10 sigma, CUSUM at its default thresholds kept about 70
> to 74 % with **Min dwell** at 1 ms, 90 % at 0.8 ms and 92 to 94 % at 0.5 ms; Schmitt kept all of
> them at each setting. If events of a given length matter to you, enter a **Shortest event to
> keep** below that length.

**Use these values** writes the changed values into the Detection form exactly as if you had typed
them: **Detect** then shows **Detect ●** (the form differs from the table on screen), the project
counts the form as edited, the end threshold stays under the start threshold, and the whole write is **one** step of
**Edit ▸ Undo**, *"Undo Use suggested settings"*, which takes every value back at once. It does
**not** run Detect, change a stored table or move a figure, and it does not touch the Preprocess
chain. The button is enabled only when something changed. The window then says *"These values are in
the form now. Nothing was detected: press Detect to run them."* Once **Detect** has run them and the
table on screen matches the form, it says *"These values are in the form and the table on screen was
detected with them."* instead. **Copy summary** puts the measurement's own plain-text summary on the
clipboard: the detector, the two inputs, the noise level and the seed, a headline, the settings now
and suggested, the false events, the planted-event table and the notes, with numbers to three
significant digits; a result that is out of date is copied under a first line that says so.
**Close** closes the window. Nothing is written to your recording or its sidecar.

**Out of date.** A result is for the settings it was measured with. If the form, the Preprocess
chain, the baseline settings, the recording or its calibration change while a result is on screen,
the window dims it and says *"Out of date — measure again."* and **Use these values** is greyed
out. If the form comes back to what the result was measured for, for instance through **Edit ▸
Undo** of the values, the result is current again. Closing the recording closes the window. **The
result is not saved in the project**: once you have read it and closed the window it is gone, so
copy the summary first if you want a record.

**Refused before anything starts.** At the button the sentence goes to the status bar and the
window does not open; at **Measure** it is in the status bar and in the window:

- no recording and channel selected (*"Select a current recording and channel first."*), or a
  recording with no sample rate or no current channel (the sentence is the run gate's own);
- a **Batch detect** already running (the run gate names it, and nothing is started). A Detect, a
  study or a probe running in this window is not refused: Measure takes its place, as any of them
  takes the place of another, and the run that was in flight is stopped;
- an open-pore reference other than Automatic (the same refusal as the three studies);
- **High-pass** on, for either detector: *"Suggest settings needs High-pass off: with it on, the
  far edge of each event also crosses the baseline the other way, and this measurement counts its
  false events on that side. Turn High-pass off and measure again."*;
- a detector that is neither Schmitt nor CUSUM: *"Suggest settings works with the Schmitt and CUSUM
  detectors only."*;
- a **Shortest event to keep** that is not below the form's maximum dwell.

Two of these are asked at **Measure** only: a **Batch detect** already running (the button still
opens the window) and **Shortest event to keep**. One more reason shows only while it measures, and a
box and the window say so: every sample lies within 2 ms of one of the recording's deepest events, so
no noise is left to count false events on. Where **Detect** would stop and ask for the **Direction** (§6),
the measurement stops with the same question.

The same recording, form and inputs give the same answer.

### Batch detect: every open recording at once

**Detect ▸ Batch detect (all open recordings)…** runs the detector selected in the Detection
panel, **Schmitt** or **CUSUM**. Its tooltip reads: *"Run the selected detector (Schmitt or CUSUM)
with its current parameters on every open recording that has a current channel and a known sample
rate, in the background. Detect the whole -1000..-200 mV series in one pass, then plot the voltage
dependence. (ML detection is not offered here — it is too slow to batch over many full
recordings.)"* With **Machine-learning model** chosen it says so and starts nothing. The detector on the form
decides, whatever table is on screen. A CUSUM batch
detects each recording as a single CUSUM **Detect** with the same form would, and gives it a CUSUM
table. A Schmitt batch hands Schmitt the same parameters and finds the same events as before.

A recording counts as detected only when it has a table of the selected detector. One that has
only the other detector's table counts as missing, and that table and its curation are left alone:
a CUSUM batch adds a CUSUM table beside the Schmitt one, and the reverse. When some recordings
already have one, the batch asks first: *"3 of 5 recording(s) already have a CUSUM detection."*
(or *"… a Schmitt detection."*), then *"Re-run all of them, or only the ones that are missing
one?"*, with **Only missing** (the default), **Re-run all** and **Cancel**. **Re-run all**
replaces those tables; when any of them hold hand curation, the prompt says how much before you
choose. **Edit ▸ Undo** (*"Undo Re-run detection"*, §9b) then brings back the table the batch
replaced, with its curation as it stood when the batch started, hand rejections made just before
it included. Undo works on the recording on screen, so select each recording and undo there.

**Each recording then shows the table the batch made.** Select any recording the batch detected
and its new table is on screen, with the detector box on that detector, as after a single
**Detect** there. That holds for a recording that last showed the other detector's table too;
that table stays in the **Table** selector. A figure that draws one table per recording, such as
**File ▸ Export ▸ Export density figure…**, therefore reads the batch's tables. The recording on screen
follows a single Detect's rule, exceptions included: a **Manual** table you chose stays on screen,
and so does a Reconciled table built from that detector's table. The batch's table is then in the
**Table** selector.

The status bar names CUSUM when it is the detector: *"Batch detecting 5 recording(s) with
CUSUM…"* while it runs, then *"Batch detect (CUSUM): 5 recording(s), 412 event(s)."*, or
*"Batch detect (CUSUM): nothing to do — every recording already has a CUSUM detection."* A
Schmitt batch reads as before: *"Batch detecting 5 recording(s)…"*, *"Batch detect: 5
recording(s), 412 event(s)."* **Cancel** stops a batch of either detector and installs nothing;
the status bar then reads *"Cancelled."*, or *"Cancelling — the run is finishing in the
background. Its result is discarded."* while the run is still winding down. After a CUSUM batch
the summary also says how many recordings raised the opposite-direction advisory (above), when
any did: *"2 recording(s) raised the opposite-direction advisory."* It does not name them; open
each recording and read its Summary. Recordings that could not be detected, for example because their
direction has to be set (§6), are named in a box, each with its reason. A table they already had is
unchanged.

**Then the voltage series.** **Voltage dependence** pools one detector's tables for the whole
series: the detector stored on the most recordings that can become a point. When two detectors
are stored on equally many, it pools the one whose tables were made most recently. So a series
that already had a Schmitt table on every recording and is then batch-detected with CUSUM plots
the CUSUM tables, and the reverse. A tie that the tables' detection times cannot settle goes to
Schmitt, then CUSUM, then ML. The window always names the detector it pooled: the *Pooled
provenance* block under **Fit details** begins *"Detector: Schmitt"* or *"Detector: CUSUM"*
(*"Detector: ML"* for ML tables). If the window was open during the batch, press its
**Refresh** to gather the new tables.

A batch is refused in three cases, each before it asks anything. The status bar says why, and
nothing is started or replaced:

- **The Baseline form holds an open-pore reference you supplied** (§5a). That reference belongs
  to one recording: *"Batch detect refused: this open-pore reference belongs to the selected
  recording and channel. Run Detect there, or explicitly choose Automatic reference."*
- **An analysis is already running, another batch included** (below). A second Batch detect
  during a batch reads: *"A batch detection is already running. This app runs one analysis job at
  a time, so the request for a batch detection was refused; nothing was started. Use Cancel in
  the window running that job, or wait for it to finish."* The running batch carries on with the
  detector it started with.
- **The maximum dwell is on and does not exceed the minimum dwell.** No recording could be
  detected with that pair, so the batch says what a single **Detect** says: *"Batch detect refused
  — maximum dwell (0.5 ms) must exceed minimum dwell (1 ms). Increase the maximum or set it to 0
  (off)."* The detector box can cause it: CUSUM's default minimum dwell is 1 ms, which is above a
  0.5 ms maximum that was legal for Schmitt.

### One analysis at a time

Only one background analysis runs at a time, across the whole app. Press **Detect** while a
**Batch detect** is running and the status bar says which run is in the way and that nothing was
started — press **Cancel** to stop the batch, or wait. It works in both directions, and it covers
Detect, Run ML, the three validation studies, a settings suggestion, the open-pore probe, a re-measure, an estimator
comparison (§9a) and a batch pass. A second **Batch detect** while one is running is refused the
same way; the running batch is not dropped for it.

The button is left enabled on purpose. A control greyed out by the batch could not tell you it was
the batch — you would be left with a dead button and a guess. The click is allowed to land, and it
is answered by name. Nothing you had running is stopped by a refused click.

Opening a file is *not* blocked by an analysis: the two touch different data.

---

## 7. The event table & characterization

Each detected event is characterized into a row of the event table. Key columns:

| Column | Meaning |
|---|---|
| `dwell_s` | Duration = `(end − start) / fs`. |
| `depth_pA` | Original blockade depth = the **median** signed in-event deviation from the samplewise baseline. Includes the full detected interval, including transitions; this definition is unchanged. |
| `amplitude_pA` | Optional, explicitly selected amplitude; its method, interval, units and audit record are saved separately. See §9. No one estimator is appropriate for every event shape. |
| `frac_depth` | `depth / |baseline|`, i.e. ΔI/I₀ (with **Normalize** on, the baseline is counted from where zero current lands, §5). **Values above 1 are a real message, not a scaling error** — see below. |
| `ecd_pA_s` | Equivalent charge deficit (integral of the deviation). |
| `max_dev_pA` | Peak deviation (honest for spikes; *not* used as the depth). |
| `snr` | `depth / noise RMS`. The Summary shows its median over the accepted events, and the noise RMS itself. |
| `rise_s`, `fall_s` | 10–90 % entry / 90–10 % exit times. |
| `n_levels` | Resolved sub-states (1 = simple square event). |
| `filter_limited` | The event is within ~2× the filter rise time — its depth is attenuated and dwell biased long. |
| `accepted` | Curation flag (checkbox) — but only half of it is yours; see below. Exports and plots honour it. |

The `accepted` cell is an **AND of two halves**: `~(too long | clipped by the edge of the span |
measured from a non-finite sample)` — a statement about whether the row is a measurement at all —
and your own curation. Unchecking always works, because a person may always reject an event the app
was willing to keep, and it drops the event from the summary count and the trace overlay.
**Checking a row the detector flagged does not.** The box snaps back, nothing is written, and a
line under the table says so and stays there. (Column names keep the `_pA` suffix as a fixed
contract; the values are in the channel's units.)

### "Accept all" does not accept everything, and it tells you what it left

Three detector flags make an event unmeasurable — `clipped_by_boundary`, `dwell>max_dwell_s` and
`non_finite` — and no bulk accept will override them: not the event table's **Accept all**, not the
Event Gallery's **Accept all shown**, not the Event Inspector's batch buttons. A grey line under the
buttons counts what was declined, with a different verb for each of three different things:

- **`3 events kept rejected: flagged by the detector as not measurable`** — the rows were already
  rejected and stay rejected. Nothing moved.
- **`2 events corrected back to rejected`** — those rows were sitting *accepted* beside a rejecting
  flag (reachable from any table written by an older build) and this gesture put them back.
  Something moved: your accepted count went **down** on a click that said "accept".
- **`7 events NOT accepted: this table has no 'flag' column, so the detector's own rejections
  cannot be read — refusing rather than guessing`** — nothing at all was accepted. The app fails
  closed rather than accepting rows it cannot check, because a silence read as success ships a
  curation that never happened.

The line is a statement about the **frame**, not about the last click. Reject one ordinary event
afterwards and the clause stays; it clears only when a new detection replaces the events it names.
The event table, the Event Inspector and the Event Gallery share one ledger, so all three carry the
same sentence — the gallery on its status line, counting tiles: *314 of 317 accepted · 3 tiles kept
rejected*. And remember that **Accept all shown** acts on the gallery's **current filter**, not on
the whole detection unless the filter is *All*.

### `frac_depth > 1` — what it actually means

`frac_depth` is `depth_pA / |baseline_pA|`, a **ratio**, so **the current gain cannot move it**: set
a gain of 1000× and every `frac_depth` in the table is unchanged (the app asserts this). So a table
whose `frac_depth` sits above 1 — the apo `…_0006_` recording's median is **3.1** — is not an
uncalibrated-gain artefact and cannot be fixed in Calibration.

What ΔI/I₀ > 1 says is that the current **magnitude grows** during the event. Two readings, and only
you can tell them apart:

1. **The events really are conductive rather than blocking** — a category your own corpus names in
   its filenames.
2. **The amplifier has a DC offset**, so `baseline_pA` is not the true open-pore current and the
   ratio is measured against the wrong denominator.

Settle it before reading any of those numbers as blockade fractions: check the sign of the excursion
against the open pore, and check the amplifier offset. The re-measure report says the same thing
whenever it produces such rows.

---

## 8. Manual measurement

Mark an event the detector missed, check one it found, or annotate a whole recording by hand. Every
hand-made event is a row in an **event table**, the same kind of row a detector writes, so the
gallery, the inspector, the Distributions page and every export see it, and **Edit ▸ Undo** takes
it back.

**Which table.** The event goes into the table named beside the **Add event** button and in the
label on the trace (`→ Manual · 37 hand-made · 2 in view`). That is the table on screen, the one the
Results panel's **Table** selector names for this channel: Schmitt, CUSUM, a study table, or
**Manual**. A channel with no table yet offers **Manual — no events yet** in the selector, and the
first event you add creates it. A Reconciled table is derived, so with it on screen an add is refused
and the status bar says to show a source table or Manual and add there. Each channel remembers the
table on screen, however it got there (the selector, a new detector run, Reconcile), and a saved
project reopens on it. A **Batch detect** also makes its table the remembered one on each recording
it detects that is not on screen (§6). A detector run does not take the screen from **Manual**.

**One event, three gestures.**

1. Zoom to a useful inspection scale with box-zoom or the **− / +** buttons in the Scan strip. At
   event scale the Navigator changes from **Full recording** to a **9× local-context** lens.
2. **Point at the event and press C.** NanoScope finds the event under the pointer and fits both
   edges to its steps; the mask appears on them. (Or double-click the trace to place a mask at the
   click. With Add events on (**E**), one drag across the event, or a double-click on it, adds it at
   once and you skip step 3: see *Add events* below.)
3. Read the **preview** on the Manual tab, then press **D**. Return, Enter, **Ctrl+M** (from any
   tab) and the **Add event** button do the same. **Shift+D** adds and moves to the next window.

After an add the mask is cleared, the trace stays where it is and the table keeps its place, so the
next event starts clean. The gallery and the inspector move to the new event when their filter shows
it; a window whose filter hides it (*Detected only*, *Unreviewed*, or *Accepted only* for an event
the recording's end cut off, which is stored rejected) keeps its filter, its event and its
selection, so your next A or R is about the event you were on. For a clean event the whole gesture
is: point, **C**, **D**.

**Keys on the trace.** They act while the trace has keyboard focus, which follows the pointer onto
the trace unless something that takes keys itself (a table, a text field, a menu, the docked Event
inspector) holds it. Measure need not be on: the keys act on the selected recording's current
channel, and **C** turns Measure on. After you close the selected recording, select one again.

| Key | Does |
|---|---|
| **C** | Catch the event under the pointer: find it and fit both edges. Turns Measure on if it is off. |
| **S** / **F** | Put the start / finish edge at the pointer, fitted to the step nearest it. The other edge stays where it is. |
| **Shift+S** / **Shift+F** | Put that edge exactly at the pointer. |
| **D** | Add the mask as an event. With only one edge set yet, nothing is added and the status bar names the key that sets the other. |
| **Shift+D** | Add, then go to the next window. At the last window it still adds and says there is no next one. |
| **G** / **Shift+G** | Next / previous window at the current zoom (the Scan step). |
| **X** | Discard the mask; Measure stays on. |
| **E** | Add events on or off (also the **✎ Add events (E)** button under the trace and on the Manual tab, **View ▸ Drag adds an event**, Ctrl+Shift+E). |
| Return / Enter, **Esc** | Add, and cancel a draw or discard the mask. These two act only when the trace got focus from a click or the pointer arriving, so a habitual Return or Esc after closing a dock does nothing until you click the trace. |

**Add events: one drag, one event.** With Add events on, drag across an event and let go: both
edges are fitted to the steps and, when both fit, the event is added at once (Edit ▸ Undo takes it
back, one step per event). The drag can be loose: each edge is looked for across nearly half of the
span you drew, at any zoom. Double-click an event to add it the same way. A drag that does not fit
both edges adds nothing; the span stays so you can fix it with S or F, or press D twice to add it as
placed. An edge drawn so far out that no step is near it says *no step near the drawn edge*: drag
closer, or press C over the event. A drag across two events adds nothing and says so; drag each one, or press D to add the span
as one. A tight drag on one event beside a neighbour nobody has added yet adds just that
event: if the fit reaches the neighbour, the edges are fitted again without crossing the baseline
before it. A drag that reaches close to the neighbour can still be refused as more than one event;
drag closer to the event's edges. Hold Shift as you let go to keep the span for adjusting (drag a tab, then D or Return).
Option-drag box-zooms while the mode is on; Esc or a right-click cancels a drag in progress. The
pane caption says *ADD EVENTS: drag adds* and the pointer becomes a cross with a small bracket while
the mode is on. It is off in every new window. Outside the mode, Option-drag draws a span to look at
before adding it with D.

**The mask.** The start edge is a `[` and the finish a `]`, in magenta-violet over a dark outline,
with a grip tab near the bottom of the pane (drag the tab or the edge to resize; the pointer shows
↔). A ring marks the sample a fitted edge snapped to. A dashed edge with a *not fitted* tag is one
the fit could not place. A single bracket means only S was pressed so far. While you drag a new span
it is dashed, with no tabs.

**Right-click on the trace** (Control-click or a two-finger click on a Mac) for: **Add event here**
(C), **Add the selection as an event** (D), **Discard the selection** (X), **Delete this hand-made
event** (over a hand-made event; one Undo step), and the **Drag adds an event** switch (E). A right drag still
scales. A right-click or a double-click on the trace's axes does nothing (a right-click there still
cancels a drag in progress).

**Fitted edges.** A fitted edge sits on the step, not where the pointer happened to be. If an edge
cannot be fitted (a ramp, a noisy shoulder), the mask keeps the placement, the label says
`start not fitted` or `finish not fitted`, and the status line says which key to press: **S** / **F**
to try again, **Shift+S** / **Shift+F** to set it exactly, or **D** twice to add it as placed (Return,
Enter, **Ctrl+M** and **Add event** ask twice too). The second press must come within ten seconds,
on the same mask; a new mask asks again. Each row records how its bounds were made (the
`bounds_source` column: `drawn`, `placed` or `fit:step`), the span you drew, and in `fit_json` the
fit of each fitted edge.

**S** or **F** moves one edge of whatever mask is on the trace, however it got there (**C**, a
double-click, a snap, a drag), and the other edge stays. The exception is the mask Measure lays down
when you turn it on (the middle fifth of the view): until you move it, **S** then **F** build a new
mask over it. With no mask, **S** or **F** sets one edge and waits for the other; until both are set
an add is refused, and the preview says which edge is missing. An event that the recording's end
cuts off ends at the last sample and is rejected automatically as `clipped_by_boundary`.

**The Manual tab** starts with the **✎ Add events (E)** button and a one-line legend of the trace
keys. **Clear mask** removes the mask and keeps Measure on, as X does. **Detect ▸ Measure event**
(Ctrl+Shift+M) turns Measure on and off.

**The preview and the statistics.** The Manual tab shows two
different things:

- The **preview** is the row the add would store, measured the way the chosen table measures its own
  events: dwell, depth, baseline, and whether the automatic rules would reject it. It says what signal
  that is (*Measured on the raw signal*, or *Schmitt's signal (low-pass bessel 5000 Hz)*) and how many
  hand-made events the channel has in each table. If the add would be refused (the span overlaps an
  event, or lies outside the stretch the detector searched) the preview says so before you press
  anything. Above 200,000 samples it says the span is too long to preview live; the stored row is
  still measured on every sample. A span with a non-finite sample (a dropout) still previews its row,
  marked *would be rejected: non_finite*; only the statistics below stay blank. **Add event** is
  available whenever there is a mask, as Ctrl+M is, and a refusal comes from the add, which says
  why.
- **Statistics (not stored)** are the unstored readout: dwell, amplitude, ΔI/I₀, level, baseline, mean,
  median, std, variance, min, max, peak-to-peak, RMS, skewness, **kurtosis** (excess), area/ECD and SNR.
  They are measured on the same signal as the preview and against the **table's own baseline and
  noise**, so the baseline here is the baseline the stored row will carry. Choose the **amplitude
  method** (`median`, `mean`, `min`, `max`, `mode`); amplitude is the signed distance from the baseline
  to that level, positive when the current moves the way the table's events do. There is no *measure
  on* choice any more: the table decides (Manual measures the raw calibrated signal; a detector table
  measures its own processed signal).

Drag either circular edge handle to resize the mask, or its shaded body to move it; both update live.

**What an add is refused for**, each with a sentence that says why and, where there is one, names
the way forward: no sample rate
declared (an event needs a dwell time; declare one on the Recording tab), a channel that is not a current
channel, a table on another clock or calibration than its recording, or a Manual table whose open-pore
estimator was changed (*Rebuild the Manual table*, or re-run the detector), a span outside the stretch
the detector searched (add it to Manual, or re-run over the whole recording), a span that overlaps an
event the table already has (select that event to curate it, so nothing is counted twice), a new
Manual table on a recording with no measurable noise (a flat trace, or most of those digitised more
coarsely than their noise), and a Reconciled table.

**Moving along the recording.** **G** / **Shift+G** (or **Scan ▶** / **Shift+→**) move by 90% of the
view; the 10% overlap keeps boundary events visible. A horizontal two-finger swipe, or a horizontal
wheel notch, or **Shift** with the wheel, slides the view along time by a tenth of the visible span; a
vertical swipe or notch moves the signal up or down. A trackpad swipe picks one axis and keeps it
until you lift your fingers. **Shift+↑** / **Shift+↓** zoom in and out around the pointer when it is
over the trace (around the centre otherwise); **+ / −** adjust the working zoom.

**Working with hand-made events.**

- They show an **M** on their gallery tile and a *Hand-made* line in the inspector; the filters
  *Hand-made only*, *Detected only* and *Merged (hand + detected)* appear when the table has them.
- **Delete** a hand-made event from the inspector's **Delete** button, or right-click it in the
  table or the gallery. Delete is one undo step, and offered only for hand-made rows: a detected
  event is rejected, not deleted. The inspector and the gallery keep their filter (*Hand-made only*
  stays on): a window that showed a deleted event moves to the next event in its own list (the
  gallery in its sort order), or the one before, and a window that showed another event stays.
  Undoing an add that the windows were showing does the same. A Delete that empties the filter
  leaves it chosen (the inspector says no events match, the gallery shows an empty page); when
  **Edit ▸ Undo** or your next add fills it again, each window shows its first event.
- **Re-running detection keeps them.** Each hand-made event is re-measured under the new run, its
  labels and note move onto a detection of the same event (several hand-made events on one detection
  keep every note, joined with `; `), and the status line says what was kept, what is now detected,
  and what was left out because the run did not search there. **Edit ▸ Undo** brings
  the previous table back.
- **Events ▸ Copy hand-made events to…** copies the events you drew in the table on screen into
  another table of this channel, measured the way that table measures; running it twice copies
  nothing twice.
- **File ▸ Export ▸ Include hand-made events in exports** (on by default) decides whether the events
  export and the training export carry them; the export's sidecar records how many were left out,
  and the training sidecar's other counts cover only the rows the export kept.
- **File ▸ Export ▸ Export event statistics…** writes the unstored statistics above for every event of the
  table on screen, every table on the channel, or every Manual table in the project, to one CSV with
  a `signal_basis` column naming each table's signal. A table measured before a calibration change or
  on another sample rate is left out and named in the status line; for the table on screen alone the
  export is refused before the save dialog, with what to rebuild or re-run first.

**A hand-made row records what it was measured under**: the table's baseline estimator, polarity and
noise level, the calibration, and the sample rate. Change the calibration or declare a different
sample rate afterwards and the table is **marked stale, never rescaled**, exactly as a detection is;
**Rebuild** on the amber line re-measures every Manual event under the live basis and keeps your
accept / reject decisions.

**Which way a Manual table's events run** is measured on the whole recording when its first events are
filed; the **Direction** setting of the Detect tab is not used. Two checks are made. Where they
disagree, or where a Detect run would stop and ask, the events you marked decide, from the current on
both sides of them. The table keeps its direction until it is emptied or rebuilt.

**Old measurements.** Earlier versions saved measurements to a separate list. If a project holds
any, the Manual tab shows them as **Old measurements (N)**: you can still go to one, remove one and
**Export CSV…** (the 32-column measurement schema, provenance stamps included), but they are no longer
added to or edited. **Events ▸ Convert old measurements to events…** turns the ones you tick into
accepted, reviewed events in this channel's Manual table (their numbers are re-measured as events, so
they can differ from the measurement's). Converted originals stay in the list and are hidden from the
Distributions plot source so nothing is counted twice. **Edit ▸ Undo** reaches both lists (§9b).

---

## 9. The event inspector

**Events ▸ Event inspector…** opens a window for stepping through detected events one at a time.

**Its own window or docked beside the trace.** It opens as its own window. **Dock beside trace**
(bottom-right of its toolbar), or **Window ▸ Dock Event inspector beside the trace**, puts it in
the main window instead, as a tab beside the Inspector panel right of the trace, so the trace stays
in view while you curate; **Own window** puts it back. The choice is remembered. Docked, it can be
dragged to the left column (not above or below the trace), and its tab's ✕ closes it — Ctrl+I
brings it back. A click anywhere in the docked inspector, or on its tab while you were typing in the
Inspector panel, gives it the keyboard; when its tab goes behind the Inspector panel the keyboard
moves to the trace, and Tab skips whichever of the two is behind, so a key never curates an event
or edits a setting that is not on screen. The toolbar is two rows in a wide window and five short
rows in the docked column (or a narrow window); the buttons keep their order. In a short column the
part under the toolbar scrolls rather than pushing the main window past the screen.

Open the Inspector before choosing the target event, or reselect that event after opening it.
A new Inspector can start at the first event regardless of an earlier table selection. The
Event spinner is a position in the filtered subset, not `event_id`; verify the ID and sample bounds.
For the current −700mV gallery table, position147 in All corresponds to ID146. To go to an event by
its ID, use **ID…** beside ▶ (Ctrl/⌘+J in the inspector's own window; docked, Ctrl/⌘+J is View ▸ Go
to event…, which moves the inspector the same way). An ID outside the current filter moves the
filter to **All**, so the Event box shows a true position, and the progress line says why.

- **Waveform.** The current around the event in the recorded **measurement domain**, replaying
  conditioning and low-pass filtering where recorded. The event region is shaded; the baseline
  and equivalent amplitude level use that same domain. The readout distinguishes original median
  depth from an optional selected amplitude, alongside dwell, ΔI/I₀, SNR, rise/fall, level count,
  and filter-limited flag. A table detected with **Normalize** on names its scale (*noise σ*, …),
  not pA.
- **Details.** **Details ▾ / ▸**, under the waveform, shows or hides the readout of this event's
  numbers. Hidden, the waveform takes the room; in a narrow column its title keeps depth and dI/I0
  whole and drops the event number, then the dwell, before them (hover the title for all of it).
  Shown, drag the bar between them to share the height; docked, the readout leads with median depth
  and dI/I0. It starts hidden when docked and shown in a window, and each is remembered. The button
  and the waveform's top-left never move when it is toggled. When the numbers are stale the button
  reads **⚠ Details** and its tooltip carries the sentence; the readout's first line is that
  sentence as a one-line chip (hover it for all of it), and each stale number keeps its own ⚠. On a
  short waveform the current axis is labelled **I** rather than "Measurement current".
- **Navigate.** ◀ / ▶, an "Event *i* of *N*" index (a position in the filter), **ID…** (go to an
  event by its `event_id`), and a **Filter** — All, Accepted only,
  Rejected only, Unreviewed, and (once a label palette exists or any event carries a label)
  Unlabelled and one **Labelled: key=value** entry per label. Keyboard: **←/→** move, **A/R**
  accept/reject, **Space** toggles. See *A curation pass* below for Unreviewed, **Advance after
  decision** and **First unreviewed**.
- **Context.** A `Context:` combo sets how much recording is *loaded* either side of the event —
  **± 3 ms** (the default), **± 30 ms**, **± 300 ms** or **Whole trace** — and the choice persists as
  you step, because it is a working preference rather than a per-event one. Below ±3 ms was once the
  hard-coded pad and therefore a ceiling: panning inside a 6 ms slice cannot answer *"was the pore
  quiet before this?"*, only loading more samples can.
- **Show in trace** (`T`) centres the main trace on the event you are looking at — the same jump as
  right-click ▸ **Go to event in trace** on its tile in the gallery — and **Gallery…** opens the
  contact sheet. The three event surfaces all link to each other now; none of them is a dead end.
- **Label.** While an event is on screen, the bar under the waveform holds the gallery's
  Label idiom for it (it stays there when Details is hidden): pick a palette entry, **Apply** writes
  it, **Clear** removes that entry's *key* (other labels and flags stay). Both record that a person
  reviewed the event, both are one Undo step, and neither moves on. A readout line too long for the
  window ends in "…" (hover the readout for all of it) rather than widening the window.
- **Curate.** Accepting/rejecting writes to the shared event table, so it flows to the table
  checkbox, the trace span overlay, the summary counts, the plots, and exports — all at once, in both
  directions. Navigating also zooms the main trace to the event.
- **Corrected boundaries on the trace.** On the main trace, an edge that is no longer where the
  detector put it (a mask drag here, **Merge with next** or another merge) is marked with a
  **dashed** vertical line, and an event drawn by hand (including one placed and fitted with the
  trace keys) has **dotted** lines at both edges. A merge that took in a hand-drawn event is dashed
  where it moved a detected edge, or at both edges when the hand-drawn event came first. Unmarked
  edges are the detector's own. **Revert** puts the edge back and
  the mark goes with it. A table saved before the app recorded the detector's own bounds cannot
  tell a moved edge from an original one, so it marks only its hand-drawn events (dotted) and the
  merges that took one in (dashed at both edges). In a reconciled table, an event whose span came
  from a hand-drawn event is dotted too. The Events tab's tooltip in the Results panel says the
  same.
- **Save without leaving the window.** The status bar names the current project and says whether it
  has unsaved changes. Press **Save Project** (use its arrow for **Save Project As…**), **Ctrl/⌘+S**,
  or **Ctrl/⌘+Shift+S**. These controls use the same guarded project writer as the main File menu;
  cancelling or failing a save leaves the unsaved warning in place. Docked, the main window's title
  carries the unsaved mark and the keys are File ▸ Save Project's own — the same writer.
- **Undo without leaving the window.** **Ctrl/⌘+Z** and **Ctrl/⌘+Shift+Z** in the inspector run the
  main window's Edit ▸ Undo / Redo (there is one undo history; docked, they are Edit ▸ Undo / Redo
  themselves). After an undo or redo the inspector
  keeps its filter and the event on screen, and the gallery its selection, as long as the restored
  table holds the same events; an undo that renumbers events (a merge) starts again from the first.
  A filter that held no event stays chosen too: when the undo or redo puts events back in it,
  the inspector and the gallery show its first event.

### A curation pass: Unreviewed, Advance after decision and progress

Both the inspector and the gallery offer the same tools for working through a detection.

- **Unreviewed** (Filter / Show) holds the events no person has ruled on yet — no accept, reject or
  label. Events with **no review record** at all (detections saved before review tracking, or from a
  detector that does not stamp it) count as unreviewed here; the progress tooltip says how many.
- **First unreviewed** (**Ctrl/⌘+U**, or the button) goes to the first unreviewed event of the
  current filter — in the gallery, the first such tile in the current sort, turning the page. If the
  filter has none it says how many remain elsewhere.
- **Advance after decision** (a tick box, off by default and shared by both windows) makes the
  *keys* — A, R, Space and the label keys — move to the next event of the current filter once the
  decision is written. In the gallery it moves only a **one-tile** selection, turning the page when
  needed; a swept selection never moves. Buttons, the Accepted box and the Label row never move on.
  A refused accept stays on the event (in the gallery under Unreviewed, where the refusal's review
  stamp takes the tile out, the selection goes on to the next tile instead of to nothing). At the
  end of the filter the window stays and the progress line says so (*End of Unreviewed · 12
  earlier*). With the option on, **Ctrl/⌘+Z** in the window also goes back to the event the last
  advance moved away from, when the undo changed that event. Decision keys never auto-repeat, so
  holding R cannot reject a run of events.
- **The progress line** — beside **First unreviewed** in each window's status bar — reads
  *Reviewed 312 / 870 · accepted 801 · labels: type=collision 40,
  type=translocation 260*. It counts the whole detection, not the current filter; hover it for the
  breakdown (unknown review records, labels outside the palette, merge conflicts). It shares the
  status bar with the project label by what each says: when both are long, the file name gives way
  first and the save state stays readable.

| Key | Event inspector | Event gallery |
|---|---|---|
| ← / → | Previous / next event of the filter | Native: move the focused tile on the page. After a decision takes the focused tile out of the Show subset, nothing is selected and the first ← / → selects the tile beside it. When the Event inspector moves on to an event of this page, its tile is selected |
| A / R / Space | Accept / reject / toggle the event on screen (moves on with Advance) | Same on every selected tile (moves on only for one tile with Advance) |
| 1–9, custom label keys | Label the event on screen (moves on with Advance) | Label every selected tile (moves on only for one tile with Advance) |
| T | Show the event in the main trace | — |
| Ctrl/⌘+J | Go to an event by its ID (own window; docked, View ▸ Go to event…) | — |
| Ctrl/⌘+U | First unreviewed event of the filter | First unreviewed tile of the Show subset, in sort order |
| Ctrl/⌘+Z | Undo (main window's history) | Undo (main window's history) |
| Ctrl/⌘+Shift+Z | Redo | Redo (main window's history), as the **Redo** button beside **Undo** |
| PgDn / PgUp, Home / End | — | Next / previous page, first / last page |
| Ctrl/⌘+A, Esc, Ctrl/⌘+I | — | Select all on the page / none / inverse |
| Ctrl/⌘+S, Ctrl/⌘+Shift+S | Save / Save As | Save / Save As |

### Choosing an amplitude and editing the red level

An amplitude is a measurement choice, not a universal description of every analyte. The original
`depth_pA` remains the median over the complete detected interval. The **Amplitude** controls in
the Curate event inspector save a separate `amplitude_pA`; they never overwrite `depth_pA`,
ΔI/I₀ (`frac_depth`), SNR, event boundaries, acceptance decisions or fitted states.

1. Open the event inspector and navigate to the event. Check the waveform, event boundaries,
   measurement units and baseline reference before choosing an estimator.
2. Choose the method from **Amplitude**:

   | Method | What it measures |
   |---|---|
   | Median depth (whole event) | Median of signed, samplewise baseline deviations over the full event. |
   | Mean depth (whole event) | Mean of those deviations; includes transitions and all occupied states. |
   | Peak excursion (whole event) | Largest signed deviation in the interval. Sensitive to noise, sampling and filtering; not automatically a better estimate. |
   | Histogram mode (whole event) | Centre of the most populated deviation bin. Bin-dependent; may represent the most occupied state, not the deepest state. |
   | Median / Mean of selected interval or state | The chosen statistic over only the explicit interval. No transition trimming is performed automatically. |
   | Manual level | A user-specified equivalent current level, converted to amplitude against the whole-event mean baseline. This is an annotated choice, not a fitted result. |

3. For a selected interval, type the absolute sample bounds or drag the **purple** interval
   handles. Start is inclusive and stop is exclusive. These controls do not move the event mask.
   **Use fitted state** copies the bounds of an already fitted state; it does not rerun a fit or
   use a fitted height as the amplitude. Adjusting those bounds makes it an ordinary selected
   interval again.
4. Press **Apply** to save the choice for this event. The readout and red level update together.
   For manual adjustment, check **Edit red level**, then drag the red horizontal line and release
   to save, or type an **Equivalent level** and press **Apply**. Moving the line across the
   baseline in the wrong event-polarity direction is refused. Switching methods or events locks
   dragging again; choosing Manual level alone does not unlock it.
5. Use **Reset amplitude** to clear only the optional choice and return the line to the stored
   median-depth equivalent. **Edit ▸ Undo (Ctrl/⌘Z)** reverses an amplitude change or reset.

For event polarity `p` (+1 for upward, −1 for downward events), the horizontal line is
`mean baseline over the measurement interval + p × selected amplitude`. With baseline drift,
this is an **equivalent horizontal reference**, not a fitted plateau or the pointwise baseline.
For legacy results without reproducible baseline provenance, the saved event baseline is used
as an explicitly labelled constant reference. If the measurement signal cannot be reconstructed,
quantitative line editing is disabled; it does not silently measure another signal.

**Apply to all…** is available for whole-event median, mean, peak and mode. Its confirmation
states that it replaces existing optional choices, including manual choices and rejected rows.
All rows must validate before any are written, and one Undo restores the previous choices.

Save the project to retain the choices. Event-table CSVs also carry `amplitude_method`, selected
sample bounds, `amplitude_units`, the equivalent level and baseline, `amplitude_status`, and
`amplitude_provenance_json` (processing, baseline and calibration references). The `_pA` suffix
is a column identifier; consult `amplitude_units` for normalized measurements. Mask resizing,
merging and re-measurement that change the reference invalidate affected optional numbers and
retain their audit history as **stale**. Reapply or reset them deliberately. Re-detection replaces
the event table and warns about losing these choices; Undo can restore the prior table.

In plotting controls, choose **Selected amplitude** / `amplitude_pA` to use the new measurement.
Existing depth plots continue to use median `depth_pA`. Missing/stale optional amplitudes do not
fall back to median depth. Warnings flag incomplete coverage and mixed methods, intervals, units
or processing references—even within one recording. Selected intervals or manual levels do not
establish that every event represents the same physical state; assess that before pooling.
None of these methods deconvolves filtering or recovers an unresolved event's unfiltered height.
Density plot-data exports include the per-event amplitude audit while the live source is being
plotted. A restored frozen amplitude map exports its saved bins and units without attaching
possibly changed live event choices; use the saved event-table CSV for the per-event audit.

---

## 9a. When the open-pore baseline changes

Every depth in the table is measured against an **open-pore baseline** — the current the pore
carries with nothing in it — and which estimator produced that baseline is stamped on the result,
next to the calibration stamp.

If a stored detection's stamp does not match the estimator now set in **Preprocess workspace ▸ Event reference** (or if the table predates the stamp entirely), the Results panel's status line turns
amber — *Depths stale — estimator changed* (or *Depths stale — predates the current estimator*) —
with **Re-measure depths** and **Details**, which shows the full sentence naming the old
estimator; and the affected columns — `baseline_pA`, `depth_pA`, `frac_depth`,
`ecd_pA_s`, `mean_dev_pA`, `max_dev_pA`, `snr`, `rise_s`, `fall_s` — carry a ⚠ in the table header
and are shown in amber. `rise_s` and `fall_s` are on that list because 10 %/90 % are fractions of
each event's *own* depth, so a changed depth moves them; they were once documented as unaffected,
and that was wrong. **Nothing is re-measured.** The values on screen are exactly the values that
were stored.

- **Events ▸ Compare baseline estimators…** measures, on *this* recording, what a re-measure
  would change: old vs new `depth_pA` per event against the y = x line, the ratio distribution, and
  how many events have a stamped baseline that moves by more than 10 (in the channel's own unit, so
  10 pA on a recording in pA; by more than the noise on a table detected with **Normalize** on). On a
  recording without the
  pathology this shows ~1.0× everywhere. Opening it changes nothing.
- **Re-measure depths** (on that line, or from inside that report) rewrites the amplitude columns
  against the configured estimator. It does **not** re-detect: every event span keeps its
  boundaries, and every accept/reject and hand-written flag survives — including ones you make
  while it is running. Edit names the step *Undo Re-measure depths*, also when the estimator did not
  change. On a table from an older project, which stored no settings, the settings recorded with its
  events are kept as its run. A calibration change is different: its line (*Depths stale — calibration
  changed*) offers **Re-run**, which re-detects, and the current curation does not survive that.
  **Re-measure depths** refuses such a table, on the status bar: *Nothing was re-measured. Re-run
  first — the calibration changed since this table was detected.* It used to measure under the new
  calibration and keep the table's old calibration stamp, so the depths had moved while the line
  went on calling them stale. **Fit sub-state levels** refuses such a table the same way: *No levels
  were fitted. Re-run first — the calibration changed since this table was detected.* A merge, an
  added or copied event and a moved edge are refused too: their rows would be measured at the new
  gain and stored beside rows at the old one. Accepting and rejecting go on working. When the
  offered action cannot run (for example the channel is overridden to voltage), the button is greyed
  and the line goes on *· Re-run unavailable: …* (on a narrow panel it gives up the verdict first,
  never the start of the reason); the whole reason is in **Details**.

Optional selected amplitudes are not silently reinterpreted under the new baseline: affected
values become stale and must be reapplied. If an amplitude choice is edited while re-measurement
is running, the late result is refused rather than overwriting that edit.

Old projects always open. They are marked, badged, and otherwise fully readable, plottable and
exportable.

**Details lists everything the table was made from, not only the first thing that moved.** The
amber line keeps its one verdict, in its order — sample rate, then calibration, then the estimator.
Under the full sentence, **Details** adds *Inputs, as made → now:* with a row for each of five
inputs, every one judged on its own: the sample rate, the calibration, the open-pore estimator and,
for a Schmitt or CUSUM table, the signal chain and the thresholds. A row that moved ends with its
own way forward — *Sample rate: 50 kHz → 25 kHz — Re-run*, *Calibration: gain 1, offset 0 → gain 2,
offset 0 — Re-run*; the estimator, which **Re-measure depths** settles, names the two estimators in
words and ends *— Re-measure depths*; the chain and the thresholds, which the form can put back,
end *— Revert, or re-run to apply*. A row that did not move says *unchanged*. A table stale on two
counts used to name only one.

A recording whose rate is no longer known is asked to declare it first (*Sample rate: 50 kHz →
unknown — Declare the rate (Inspector ▸ Recording ▸ Sample rate / time unit…), then Re-run*), and
an input a table never recorded — a table from an older build — says so and is not compared
(*Sample rate: not recorded with this table, so it is not compared.*). On a reconciled table the
rate, calibration and estimator rows end *Refresh sources first*; on a Manual table, *Rebuild*; and
when the open-pore reference changed, the calibration and estimator rows end *Run detection* — a
fresh detection, not a re-measure.

**A fit says when the events it fitted have changed.** A dwell or depth fit records which accepted
events it fitted and the values it fitted, not only how many. The Fits tab therefore stops showing
it as current when an accepted event is swapped for another, resized or re-measured, even at an
unchanged count, and says so: *… the fitted events changed since the fit (swapped, resized or
re-measured) — press Fit to fit it as it stands.*
**Generate Report figures…** does not draw such a fit either: it refits the histogram afresh, and
the status line says why (*saved fit is stale (the accepted events changed since it ran)*). An edge
drag re-measures that event's depth, so after a resize both fits read this way; a merge of rejected
events changes nothing a fit used and leaves it standing. A fit saved by an earlier build carries
no such record and is judged by its count, as before.

### Re-detect, do not re-measure — for anything that uses the span

This is the catch in the paragraph above, and on the reference recording it is **larger than the
depth correction it is fixing.**

A re-measure keeps every event boundary exactly where it was. That is what protects your curation —
and it is also the limitation, because the old estimator did not only mis-stamp the depths. It fed
the detector's threshold too, and a baseline that dives into each blockade **rises and falls with the
event**, so the Schmitt trigger re-crosses inside it and one long blockade is emitted as a string of
short fragments. Detected fresh on the apo `…_0006_` recording, identical detector settings, one
estimator swapped:

| estimator | events | median dwell |
|---|---|---|
| block median, 10 ms (the old default) | 1641 | 0.44 ms |
| block median, 200 ms | 327 | 17.48 ms |
| masked median, 0.5 / 0.1 s (the app default) | 315 | 17.56 ms |
| masked median, 2.0 / 0.5 s (what the probe proposes for this file) | 275 | 18.18 ms |

The event count falls **5×** and the median dwell rises **40×**. Neither is a mask or a merge
artefact: the 200 ms block median uses no event mask and no dilation at all and already gives 327
events at 17.48 ms. Total blocked time goes 1.80 s → 4.60 s.

So a re-measured table has **correct depths measured against dwell times the old estimator got
wrong.** For a depth histogram that is fine. For **a dwell-time fit, an event rate, `ecd_pA_s`, or a
depth-vs-dwell scatter** — anything that integrates or bins over the span — **re-detect**, and expect
a different number of events. Since a re-detection is now recoverable with a single Ctrl/⌘Z (§9b),
this is no longer the costly choice it used to be.

`start_idx`, `end_idx`, `t_start_s` and `dwell_s` are bit-identical before and after a re-measure.
That is exactly why. And for the same reason, **never pool a re-measured table's dwells with a fresh
detection's** — on this file they differ by 40×. Depths measured under different baseline
configurations are not poolable either; carry the configuration with the number, which is what the
`baseline_fingerprint` in `provenance` and in every export's `.meta.json` sidecar is for.

---

<!-- The section's old anchor, from when it covered the event table alone: other documents (MANUAL_ZN_WORKFLOW.md) still link to it. -->
<a id="9b-undoing-a-change-to-the-event-table"></a>

## 9b. Undoing a change

**Edit ▸ Undo (Ctrl/⌘Z)** takes back your last change, and the menu names the step it will undo —
*"Undo Re-run detection"*, *"Undo Merge events"*, *"Undo Resize event mask"*, *"Undo Edit event
amplitude"*, *"Undo Accept all events"*, *"Undo Apply calibration"*, *"Undo Declare 25,000 Hz"*.
**Redo** is Ctrl+Shift+Z / ⇧⌘Z. There is one Undo, not one per panel: whichever of the things below
you changed last is what a press takes back first, then the one before it — on the recording on
screen (see below). It covers every edit that changes what the next number will be:

- **The event table on screen.** A re-detection, a merge, an accept/reject, a batch Accept-all /
  Reject-all, a mask resize in the Event Inspector, a hand-made event (added, deleted, copied or
  carried into a re-run), a re-measure, and amplitude choices, red-level edits and resets. An undo
  restores the table **exactly** — the accept/reject decisions, optional amplitude audit fields,
  any flag token you typed, and the hand-added markers.
- **The old measurement list** (§8). Deleting rows is a step like any other — *"Undo Delete 3
  measurements"*. The confirmation before deleting stays, because knowing there is something to
  recover is a different job from being able to recover it.
- **Saved figures** (§10). Deleting one from the Analysis Explorer is a step — *"Undo Delete 1 saved
  figure"*, *"Undo Delete 3 saved figures"* — and what comes back is the figure itself, not a redraw
  of it: the captured picture, its exact plotted numbers and its provenance, under its own name and
  in its own place in the project. The confirmation before deleting stays, and now says the deletion
  can be undone. Saving a figure is not a step (nothing is lost by saving one), renaming one is not
  either (a name can be retyped), and this one history covers the project's figures however many
  recordings are open, because a saved figure belongs to the project rather than to a recording —
  which is also why these steps are offered with no recording selected at all.
- **Whether an event table exists at all** — both halves of it, since 2026-12-17. **A first
  detection is a step**, so "I ran Schmitt and changed my mind" is one Ctrl/⌘Z (*"Undo Schmitt
  detection"*) — and it is a run like any other, so if you changed settings and then ran, that one
  press takes the detection AND those settings back together (*"Undo Schmitt detection and 1 setting
  change"*, as *Undoing a run takes back the settings that led to it*, below, describes for a
  re-run). **Events ▸ Discard this detection table…** throws a table away on purpose
  (*"Undo Discard the Schmitt table"*). Discarding asks first, names what the table holds — its
  event count and the work you did by hand — and says what comes back: the table itself, with its
  curation. What does not come back is that table's own undo history: the steps you took inside it
  go with it, which is also why the next run there is a first run again. Discard is per table, so a
  channel with two detectors' tables keeps the other one and shows it.
- **Your saved libraries** — the preprocessing protocols and the ML model presets (§6). Saving,
  overwriting, renaming, deleting and importing are each a step, named for what you did (*"Undo
  Delete protocol ‘mains’"*, *"Undo Overwrite model preset ‘run 3’"*, *"Undo Import 4 protocols"*).
  Saving under a free name is a step too, and it has to be: the entries are keyed by a name you
  retype, so only a straight sequence of every write can promise that an undo never puts an older
  chain on top of one saved later. The confirmations before overwriting and deleting stay, and now
  say what takes the write back. These steps are the library's, not a recording's, so they are
  offered with no recording selected at all; opening a project clears them with everything else.
- **A project source's name and colour** (§11c) — the alias and ink you set in **Project
  sources…**, from a plot window's source list, or with the Recordings panel's **Layer colour…**
  (*"Undo Rename source “Apo −700 mV”"*, *"Undo Recolour source …"*, *"Undo Reset the colour of
  …"*). The trace follows the step back. An undone colour returns the source to the palette colour
  of its own slot, which is what clearing a colour means. A project keeps the appearance of sources
  whose recordings are closed, so these steps are the project's rather than a recording's.
- **The settings of the table on screen** — the Detection form (the signal chain and the
  thresholds), the ML form and the Baseline form, with one history for each event table. A chain
  or threshold edit, a stage ticked on or off in Filters & drift, notch lines sent from the
  spectrum, a protocol recalled, a model preset loaded, Revert, a stage's Revert or Reset, the
  values taken from Suggest settings… (§6), and the baseline's Reset automatic windows and Use
  automatic reference are each a step. A step is named from what changed
  — *"Undo Change start threshold 5 → 6"*, *"Undo Turn on notch"*, *"Undo Change 4 settings"* — or after the
  action that made it — *"Undo Recall protocol ‘Zn2-insulin (zn_30h)’"*, *"Undo Reset Notch
  stage"*, *"Undo Use suggested settings"*. Typing in a field becomes one step once you pause for
  700 ms, or sooner when anything else
  is recorded inside the pause — a curation click, a calibration Apply — so the edit is always the
  older step and Ctrl+Z takes the newer one first. Settings changed before a recording and channel
  have any table belong to the first table they get, wherever that table is made: on screen, or by
  a batch run or a Detect that lands while you look at another recording. If you change a setting
  while that first run is undone, Redo brings the table back without it, and Undo offers it again
  once the table is gone.
  - When they produced it (a Detect, or a batch launched from that same form with nothing changed
    since, ML and open-pore reference included), its next run does not take them with it.
  - When they did not, they stay on the form, and its next run does.

  Switching the detector box is not a step, and neither is the minimum dwell and merge gap it moves
  to the other detector's defaults. Those two settings follow a recording's first table the same
  way, as long as you did not type them: where the app put them at the other detector's defaults,
  they take the table's values. A value you typed stays as your edit. (A project does not record
  which were typed: in an edit a reopened project brings back, a value at the other detector's
  default follows the table.) An Undo or Redo the switch leaves with nothing to change is withdrawn.
- **Calibration**, per channel: *Apply* and *Reset to default*, the **Treat this channel as**
  override with them (*"Undo Reset calibration"*). The sidecar follows the calibration: an undo puts
  `<your recording>.npcal.json` back exactly as it was before the step, byte for byte — removed
  when the step had created it, written back, note and all, when a Reset deleted it. It does not
  ask first; the status line, and the Calibration panel's own line, name what happened to the file
  instead (*Undone: Reset calibration · saved to pore.abf.npcal.json.*). A file that is no longer
  as the step left it is left as it is, and the line says so. See §3.
- **The time base**, per recording: a declaration under **Inspector ▸ Recording ▸ Sample rate / time
  unit…**, or its removal (*"Undo Use the file's own time base"*). A segment follows its recording's
  declaration, so the step belongs to the recording.
- **The acquisition bandwidth**, per channel, under **Inspector ▸ Recording ▸ File details ▸ Acquisition
  bandwidth…** (*"Undo Change acquisition bandwidth"*).

Undoing a setting never re-measures anything; the stamps do the rest. Undo the calibration change
that turned a table's line amber and the line goes away, because the table matches its calibration
again.

**And any edit that reaches the table by a path nobody announced.** That is deliberate, and it is
what makes the guarantee worth relying on: an edit that changed the table without telling the undo
stack is committed anyway, the next time anything asks — when you open the **Edit** menu, when you
**save the project**, when you press **Ctrl+Z**, or when you **quit**. It lands with a derived label
("Edit events"; a calibration change nobody named reads "Change calibration (gain 1 → 2)") instead
of a named one. A forgotten door costs you a word, never a row — and because a quit and a save are
two of those four moments, an unannounced edit also reaches the dirty flag and therefore the save
prompt.

**Ctrl+Z never silently changes a recording that is not on screen.** A press takes back the newest
step that belongs to what you are looking at: the event table on screen and its settings, the
measurement list, and the calibration, time base and acquisition bandwidth of the recording on
screen. The history is per event table, so a step made on another table or recording waits there,
and when that is all there is, the menu says where instead of going quiet:

- *"Undo — nothing on this table; the CUSUM detector (3 steps) on this channel"* — another table of
  this recording and channel holds steps, curation or settings: they are one Table selector switch
  away;
- *"Undo — nothing to undo on this event table"* — the session holds steps, but none that a press
  from here may take: event history on another table or recording, everything on this table
  already undone (**Redo** is offered then), or the settings of another table or channel of this
  recording, which wait for their table;
- *"Undo — nothing on this recording"* — no event table has any history at all, and the only steps
  left are settings of a recording that is not on screen.

Redo says the same in its own words (*"Redo — nothing to redo on this event table"*). Select that
recording or table and its steps are back on the menu. A press from any other window keeps the same
rule.

**Undoing a run takes back the settings that led to it.** Change the settings, run detection, and
one Ctrl+Z restores both the previous table and the settings it was made with; the menu says so —
*"Undo Re-run detection and 2 setting changes"* (*"… and 1 setting change"*). Redo replays the
settings, then the run. Only the setting changes made on that table **just before** the run join
it: one separated from the run by other work — a curation click, say — stays a step of its own, and
one made while the run was working is newer than the run, so Undo takes it back first. A
table's **first** run is the exception: the settings that made it go with it even when other work,
such as a calibration, came in between, and that other work is taken back by its own press. A
**Re-measure depths** takes the settings before it along in the same way (*"Undo Re-measure depths
and 2 setting changes"*).

**Redo is kept for each table and each setting.** A settings step ends only its own setting's Redo,
and a step on an event table never ends a setting's: applying a calibration after undoing a
curation click leaves that click's **Redo** in place, and a curation click leaves an undone
calibration's **Redo** alone. While an edit of a form is still waiting to become a step, that
form's **Redo** is not offered, because the edit ends it.

**The same Undo from every window.** ⌘Z and ⇧⌘Z run Edit ▸ Undo and Redo from the Preprocess
workspace, where the chain is edited, as they do from the Event inspector and the Event
gallery; the gallery has a **Redo** button beside its **Undo**, and each says in its tooltip which
step it would take. A text field, spin box or editable list you have typed in keeps ⌘Z for its own
typing, in every window. A field you only clicked or tabbed into, a value stepped with a spin box's
arrows, and a pick from a list are not typing: ⌘Z then undoes the last change. A table cell you are
editing keeps ⌘Z while its editor is open; press Esc first. Plot windows are the exception, on purpose: there ⌘Z undoes the plot's own history
(§10), and Edit ▸ Undo never reaches a plot.

**What it does not reach.** The view — zoom, which has its own Back / Forward, layer visibility,
colour and time offset, Overlay / Stacked; your libraries of plot presets and templates, which are
preferences kept on this computer and are edited from inside a plot window, where ⌘Z is the plot's
own history (a saved project carries a copy of them, §11c; deleting or replacing one asks first,
and an **Undo delete** button beside those buttons puts the last one back until NanoScope closes);
fits, which a Fit press simply replaces; and the study windows, which keep their own records. Your
protocols and model presets used to be in this list and are now in the one above.

Two things to know:

- **Re-running detection replaces the table, and now says so.** The status bar reports what the
  replaced table held ("6 events, 2 rejected by hand and 1 hand-added") and points at Undo.
  Curation is still not carried into a fresh detection — undo is what gets it back. The counts are
  the ones **you** made: a rejection the detector itself made (too long, clipped by the edge of the
  span, measured from a non-finite sample) is re-derived by the next run and is not quoted, because
  nothing about it is lost. This holds when you press Detect a second time with the settings
  unchanged, which is the commonest case and the one that used to pass in silence.
- **Closing a recording is the one remaining one-way door.** A closed recording takes its results
  *and its history* — its tables' steps and its settings' — with it, so closing a recording that
  carries detected events asks first and names them. For a **segment** it says the thing that
  matters: a segment is held in memory, not on disk, so there is nothing to reopen and nothing to
  detect again. Save the project first. **Opening a project** clears the session and therefore
  every history, for the same reason. Nothing else in a project is one-way: deleting a hand
  measurement, which used to be the second door, is now a step like any other, and so is deleting a
  saved figure, which used to be the third, and throwing an event table away, which until
  2026-12-17 was not a thing the app would do at all.

**How far back it goes.** Each event table keeps up to 30 steps, within a 128 MiB budget for the
whole session, and the measurement list and each setting — a table's forms, a channel's
calibration or acquisition bandwidth, a recording's time base — keep 30 of their own. The per-table
depth matters when several recordings are open: curating one recording no longer uses up another's
history, and undoing on one no longer ends the other's redo branch. A step is never dropped in
silence. The moment the oldest one goes, the status bar says so — *Undo history for “pore.abf” is
at its 30-step ceiling — its oldest step has been dropped and cannot be undone.* — and once you
have undone back to the floor, the menu says why it stopped rather than showing the never-edited
wording: *"Undo — this table's oldest history was dropped at the 30-step ceiling (4 steps lost)"*,
or, for a setting of the recording on screen, *"Undo — this recording's oldest settings history was
dropped at the 30-step ceiling (1 step lost)"*. If the memory budget binds first, the status bar
and the menu name that ceiling instead — *Undo history for “pore.abf” is at the 128 MiB memory
ceiling — its oldest step was dropped and cannot be undone.*, and *the memory ceiling* in the menu.
Each step that holds an earlier ML run also holds that run's probability (the **ML confidence
track**, §4: one byte per analysed sample), and that counts toward the budget, so on a long
recording a handful of ML re-runs can reach the memory ceiling well before 30 steps. Curation steps
on one run share its probability and count it once.

**Undo history lasts for the session.** It is not saved with a project and crash recovery does not
keep it (§11b), so a reopened project has its tables and settings as they were saved, and nothing
to undo.

**Keyboard curation on the event table.** Click a row, then `j` / `k` move down / up, `a` accepts,
`r` rejects and `f` marks the row with your own flag. `f` **adds** your mark to whatever reasons the
row already carries (`clipped_by_boundary`, `dwell>max_dwell_s`, …) rather than replacing them, and
your mark survives a merge, a mask resize and a hand-add.

---

## 9c. Reconciling detectors & building training labels

NanoScope can be the annotation and export front end for a supervised-learning dataset. It keeps
the detector proposals, your positive and negative review decisions, structured event labels, and
the provenance needed to reproduce the regions. It does **not** train a model inside the app; use
the exported table and sidecar in the StudentModel notebook or another external training pipeline.

### Build a reconciled candidate table

1. On one recording and current channel, normally run **at least two detector types** — for example
   Schmitt, CUSUM, or ML. Agreement (`support > 1`) requires the **same analysed range**;
   a union (`support = 1`) can combine compatible source tables with different fully recorded
   coverage. When coverage is unknown, non-nominal, inconsistent, or a hand-added event falls
   outside a detector's analysed span, NanoScope keeps the rows but suppresses the event rate rather
   than guessing at an exposure time. Reconciliation does not treat two
   runs of one detector as two independent votes. There is one useful single-source exception: a
   detector table containing both automatic candidates and `added=True` missed events is eligible,
   so a manual mark can converge with an overlapping detector candidate.
2. Use the **Event table** selector above the table to choose a **source detector table**. If a
   detector missed a real event, point at it on the trace and press **C** then **D** (or bracket it
   with **Detect ▸ Measure event** and press **Ctrl+M**). Do this *before* reconciliation. A
   Reconciled table is a derived, curation-only view: add, merge, resize/revert a mask, or re-measure
   a baseline in a source table, then reconcile again. An event added while a source table is shown
   goes into that table as a reviewed, accepted, hand-added candidate, so it takes part in
   reconciliation. An event added to a channel's **Manual** table is a source too, as one more table.
   Adding while Reconciled is shown is refused with a sentence that says so.
3. Choose **Events ▸ Reconcile detector results…** and tick the source detection(s). The command
   is available with either two source detector tables, or one table containing both automatic and
   hand-added candidates. Multiple sources must agree on calibration, baseline measurement
   contract, units and **Normalize** scale, sample rate, event polarity, and (when agreement is
   required) analysed range;
   Preview names a mismatch instead of combining unlike measurements.
4. Set **Minimum temporal overlap**. Two candidates may join when their shared time is at least
   this percentage of the **shorter** candidate. The 50% default tolerates modest boundary
   disagreement without joining events that merely touch.
5. Set **Required detector support**:

   - `1` is a **union**: keep a candidate found by any selected detector.
   - A value between 1 and the number of sources is **agreement**: require at least that many
     independent detector tables.
   - The number of selected sources is an **intersection**: every selected detector must support
     the candidate.

   With the single mixed source/manual exception, support stays at `1`; it is deduplication, not a
   claim of cross-detector agreement.

6. Leave **Keep manual-only events** on when building supervised-learning labels. It retains an
   event you added by hand even if no automatic detector found it. Turn it off only when the
   dataset intentionally requires automatic support for every row.
7. Press **Preview**. Check the input, overlap-group, output, converged, filtered, manual-only, and
   unresolved-label-conflict counts. Nothing is stored until you press **Create reconciled table**.

The result is stored as a separate **Reconciled** event table. The source detector tables and all
of their curation remain unchanged. Use the **Event table** selector to switch among them; switching
changes the table being viewed, not the data that are stored. Reconciliation keeps the whole row
from one canonical contributor rather than averaging scientifically incompatible measurements,
and records every contributing source in its provenance. Because canonical rows may come from
different detector conditioning chains, baseline re-measurement, event insertion, and merging are
done in a source table followed by a new reconciliation; mask resize/revert controls are blocked on
the derived table for the same reason. Fit-substate-level and Event-subpopulations analyses also
rebuild events from one waveform, so run those on a source detector table; plots and distribution
fits over already-stored Reconciled columns remain available.

The Reconciled table is a provenance-bearing snapshot. If a selected source is later rerun, edited,
removed, or otherwise no longer matches its stored fingerprint, a stale-lineage line in the
Results panel (*Source table changed*, with **Details**) keeps the snapshot viewable and exportable
but tells you to inspect the source tables and reconcile again.

### Review and label the result

Open **Events ▸ Event gallery…** for bulk work or **Events ▸ Event inspector…** for one event at
a time. Accept/reject decisions write to the selected Reconciled table. Define structured labels in
**Events ▸ Event labels…** and apply its `key=value` entries in the gallery or inspector; applying
a label records that the row was human-reviewed. The label palette, table, and review state are
saved in the project. Both windows keep the project name and Saved/Unsaved state visible at the
bottom, and both accept **Ctrl/⌘+S** or **Ctrl/⌘+Shift+S**, so a long labeling pass never requires
returning to the main window just to save.

If contributors carry different values for the same label key, Preview reports an **Unresolved
label conflict** instead of guessing. The row's `consensus_label_conflicts` column names the affected
key, while `flag` preserves the competing values with a `|` marker (for example
`molecule=apo|holo`). Inspect the row and apply the correct value. The training-export warning
defaults to **Cancel**; resolve the conflict before training unless an external cleanup step is
deliberate.

If overlapping contributors carry contradictory human accept/reject decisions, NanoScope likewise
does not choose a class silently. The row is marked in `consensus_curation_conflict` as
`accepted|rejected` and is excluded from **Reviewed decisions** until you explicitly press Accept or
Reject in the table, gallery, or inspector. That explicit action clears only the decision conflict;
label conflicts remain until the affected structured label is corrected.

Digits `1`–`9` always select palette positions. A custom label may also use any unique, single
character hotkey except the reserved curation/navigation keys (`A`, `R`, `T`, Space, case
insensitive); the same hotkey works in the gallery and inspector. The label editor highlights an
invalid or duplicate hotkey and will not save it.

### Export the labelled examples

Choose **File ▸ Export ▸ Export events for training…**, then choose exactly which population to write:

- **Reviewed decisions (recommended)** writes human-reviewed positives **and negatives**. It
  excludes untouched detector candidates and purely automatic rejections, making it the safest
  starting point for supervised learning.
- **Accepted candidates** writes accepted rows, including rows nobody has reviewed yet. This is a
  candidate set, **not curated truth**.
- **All raw candidates** writes every row, including automatic detector rejects. Use it for an
  explicit downstream triage or cleanup workflow, not as ready-made labels.

CSV and Parquet exports include event regions, the accepted/added state, dynamic columns rebuilt
from the structured labels, and a `.meta.json` provenance sidecar. For a Reconciled table that
sidecar also carries the reconciliation membership and matching contract. Keep each table beside
its sidecar.

Save a `.nanoscope` project before closing. A project preserves the source detections, the separate
Reconciled table, curation, labels, and label palette, so the labeling session can be resumed.
NanoScope is not an annotation database and currently has no dataset-split manager, annotation
import/round-trip, reviewer identity or timestamps, edit audit log, or inter-annotator workflow.
Those steps need an external dataset/versioning pipeline.

---

## 10. Population plots & machine learning

**Analysis ▸ Distributions…** opens the **Distributions** page of the Analysis Explorer over the per-event
tables the app holds:
**one source per (recording, channel, detector result) with at least one row** — Schmitt, CUSUM, ML,
Manual and Reconciled tables are offered separately, segments included — plus any **old manual
measurements** not yet converted to events.
**Use accepted events only** is ticked by default; untick it to plot the rejected rows alongside the
kept ones.

The page opens with **Data & analysis** showing **Sources** and **Plot**. The remaining groups
are **Fit display** (confidence band and residual strip), **Groups** (features and clustering)
and **Import plot settings** (**Import JSON…**). Named templates are reached through
**New ▾ > From recipe…** and **Export ▾ > Save as recipe… / Manage recipes…**. Fit choices stay inside Plot. Use **Update plot** in
the common toolbar to commit all pending source, plot, KDE and fit choices together. Use **Format**
for the figure's look, and **Export ▾** for images, data and configuration JSON. **Lasso select**,
its Pan/zoom mode indicator and **Reset view** sit on the status line.

### First use: sources, controls, then commit

1. Choose **Data & analysis**. Check the source rows you intend to analyze and verify their
   recording, channel and detector identity. A highlighted row is only the row selected for
   editing its name or source colour; its checkbox decides whether its events enter the plot.
2. Choose **Histogram**, **Scatter**, **KDE (density)**, **Event-count heatmap** or **PCA** and
   the appropriate measurement columns. Check **Use accepted events only**, units and
   normalization deliberately.
3. Press **Update plot** in the common toolbar: all pending source, plot-type, column and fit
   proposals are applied together. Selecting a fit does not commit it in isolation from a proposed
   source change. The pending count indicates proposals; the displayed picture may still be the
   previous result.
4. Read **Result** and expand **Details — methods and provenance**. Only then choose
   **Format** to style the figure, and export or save a named snapshot.

A live Distributions page normally draws when first populated. Its **Refresh** button in Sources,
and the Explorer's **Update plot ▾ ▸ Refresh from recordings**, repull stored event/manual sources and can redraw; they
are not just list updates. Existing checked sources are retained where possible, but previous
PCA/clustering results are cleared when new source tables are supplied. Refreshing a saved
analytical snapshot explicitly returns that view to current inputs. Save a Figure Library copy
first if you need to retain the old picture and numbers.

A change in the session (a re-detection, a merge, curation, a recording closed) marks a plotted
Distributions figure **Stale** (one reopened from a project goes on reading **Saved result**) and
changes nothing on it. Its next **Update plot** draws the current event tables of the recordings it
ticks. When one of those tables is no longer the session's (it was replaced by a re-detection or a
merge, the recording was calibrated again, or nothing is left of it: a detection with no events, or
manual measurements all removed), the figure takes the session's tables as **Refresh from
recordings** does: PCA and clustering are cleared with them. A table that is gone leaves the figure:
if the Sources list holds another table, that one is ticked and drawn in its place; if not, the
figure reads **No data**, its typed title and that recording's legend name are reset (one Undo
step), and it stays so until **Refresh from recordings** finds something. Accepting or rejecting
events does not replace the table of a figure that has stayed open: **Update plot** redraws from
that table and leaves PCA and clustering as they were (run them again to include the change); a
figure reopened from a project, duplicated or opened later holds its own copy and takes the curated
table like a replaced one. A ticked recording that is no longer open keeps the table the figure
holds for it, in the same row of Sources; an unticked one leaves the list when the figure takes new
tables. A detection on a recording the figure does not tick leaves the figure, its PCA and its
clustering as they were. A figure that has never been plotted takes the session's current list at
its first **Update plot**, new recordings included; on a plotted one, **Refresh from recordings** is
the explicit way to bring in a new recording.

Not every numerical control waits for Plot: bin count, normalization and some log/geometry
controls redraw an already active plot. Source, plot-type, column and fit proposals, and the
histogram's **KDE overlay**, use the explicit commit described above; a bin, normalization or log
change redraws the bars but does not draw a ticked overlay that has not been applied.
Appearance-only edits restyle the existing result without running those analyses or applying
pending proposals. After changing any numerical control, inspect the result and its state before
assuming the canvas is unchanged.

**A source measured under settings that have since changed says so.** When a drawn source's table
is stale — its calibration, its sample rate or its open-pore estimator changed after it was
detected — **Details — methods and provenance** says so (*⚠ STALE: dwell_s*) and names the columns
that change with it (*STALE: dwell_s on this plot is not what a fresh run would measure now …*), by
the same rules as that table's amber line in the Results panel (§9a); nothing is recomputed. The
sample rate and the calibration are judged for every table the
plot draws; the open-pore estimator only for the table on screen, because it is judged against the
Baseline form, and that form belongs to the table on screen. The mark follows a Baseline-form edit
as you make it, once the knob stops, and keeps your zoom; a plot of columns the edit does not touch
is not redrawn. Distributions used to check the
calibration alone. **Generate Report figures…** asks the same question before it writes anything
(§12).

### Comparing two of anything

The source picker is a **checkable list**, not a single choice. Tick two or more and the histogram
and scatter **overlay** them, each in its own colour-blind-safe colour, with a **legend** naming
each. That is the two-pore comparison and the two-segment comparison; a segment named identically
to its parent still gets its own row, because sources are identified by their stable project key
rather than by their display name.

Three behaviors help organize the comparison; none establishes scientific comparability:

- **Shared bins + normalization.** All drawn sources use ONE set of bin edges, and the y quantity is
  selectable — **count**, **density** or **probability per bin**. It switches to
  *density* as soon as a second source is shown, unless you have already selected a normalization.
  This removes the simple event-count scaling that would otherwise differ by 25-fold between
  5,000-event and 200-event recordings of identical shape. It does not correct calibration,
  detection efficiency, acquisition duration or sampling bias. Density is counts divided by
  `n × bin width` in the scientific unit, then receives the inverse display-unit factor.
  Dwell density is shown in 1/ms; its integral is preserved on the displayed linear-ms measure.
  A logarithmic axis is still a different measure: visual area in log coordinates is not promised
  to be one. Check the printed y-axis units.
- **One fit per source.** With a fit enabled each source is fit **separately, using its own
  detector's resolution** — its own `min_dwell_s`, its own filter-limited exclusion, its own
  right-truncation state. Two sources are never pooled into one number, and one recording's
  detection floor is never applied to another's dwell times. Every τ (with n) is named by source in
  the legend and in **Details**; if the sources were detected at different resolutions, the window
  says so.
- **Colour has one owner.** With more than one source drawn, colour means **source**, and the
  cluster split is disabled (and says why). With a single source, colour means **cluster**.

> **Two recordings on one axis are not automatically comparable.** The app checks tracked
> conditions such as merge state, baseline/reference settings, signal domain and current
> calibration for the measurements being drawn. Read the short warning below the canvas, then
> expand **Details — methods and provenance** for the full comparison verdict. Warnings are
> deliberately not printed in the plot title or artwork. Exporting a clean picture does not
> resolve those warnings; retain the methods and caveats in your figure legend, project or bundle.
>
> Histogram density/probability normalization only changes the count scale. Fractional depth
> `depth_pA / |baseline_pA|` can cancel a common multiplicative gain applied consistently to depth
> and reference, and it is the same with **Normalize** on or off (§5), except for events the model
> input clips. It does not rescue an incorrect open-pore reference, inconsistent offsets, a
> high-passed table of an earlier version or detection/curation bias. Do not treat the app's
> suggested alternative axis as a calibration guarantee. In the historical apo example, re-detecting the −700 mV
> recording using the −600 mV recording's baseline windows moved median fractional depth by
> 11.3%; that sensitivity is a reason to inspect each recording, not to share its settings blindly.

### Plot types

- **Histogram** — any numeric column, adjustable bins, linear/log x (a dwell column opens on log x,
  every other column linear, until **Log x** is set by hand), linear/log y, a **Normalize**
  choice (`count` / `density` / `probability per bin`), a **Colour by** choice
  (`None` / `Cluster`), and an optional **fit overlay**. Five families: **exponential** (the classic
  escape model — monotonic linear-time density, with no interior mode), **gamma (peaked)** and **inverse-gaussian (first
  passage)** (densities *with* a mode, for a dwell histogram that peaks away from zero),
  **exponential + gamma (bimodal)**, and **gaussian-mixture**. The four dwell families are all
  truncated half a sample below the shortest dwell the detector keeps and, with **Max dwell** on, half
  a sample above the longest, because a dwell is a whole number of samples; compare BIC only over the
  same fitted observations and range.
  A peak in log-spaced-bin counts alone does not rule out an exponential. Choosing a family is a **proposal**: press
  **Apply fit** beside the combo to draw it (the button carries a ● until you do). It used to fit and
  draw the moment you picked, so walking the list merely to read the options ran five maximisations,
  one of them a nine-second optimisation. Beside the
  family: **Fit components** 1–4 with an **Auto (BIC)** option (exponential and gaussian-mixture
  only — the other three have a fixed parameterisation), a **Fit range** min/max in the axis unit
  shown — a *truncation*, not a crop: the likelihood is renormalised to the range, so BIC is only
  comparable between fits over the same range. A fit over a typed Fit range is not saved for
  Generate Report figures, and the report never draws one. It uses the table's saved whole-column
  fit if it has one it can use, or fits the whole column afresh, and the FIT RANGE line in Details
  says which. Clear the Fit range to keep the fit for the report. Beside it is
  **include filter-limited events**, off by
  default, which excludes events whose dwell is within ~2× the filter rise time (depth attenuated,
  dwell biased long) and reports the excluded count in **Details**.

  **KDE overlay** draws one Gaussian kernel density estimate per drawn series — per ticked source,
  or per cluster when the histogram is split by cluster — as a dotted line in that series' colour,
  so it cannot be mistaken for a fit. The bandwidth is Scott's rule, the one the violins use, and
  the curve covers each series' observed range. It is drawn in the bars' own y quantity: for
  **count** it is `n × bin width × f`, for **density** it receives the same inverse display-unit
  factor as the bars (1/ms for dwell), and for **probability per bin** it is `bin width × f`. On a **log x** axis the bins are evenly spaced in log10, so the KDE
  is estimated on log10 of the column too and drawn to match the bars at every decade. Ticking the
  box is a proposal: press **Update plot** to draw it. **Details** names each series' bandwidth,
  in the axis's time unit or, on log x, in decades. A Gaussian kernel spreads a little probability
  past the data's edges (below zero for a dwell on a linear axis), so next to a hard edge such as
  the detection limit the curve reads below the bars. A series with fewer than three values, or
  only one distinct value, gets no curve, and Details says so. Nothing is sampled: a series of more
  than 250,000 values gets no curve rather than a curve of a subset. Opening a project does not
  recompute a saved overlay; the plot shows **Plot ●** until you press it.
- **Scatter** — any X vs any Y (e.g. amplitude vs dwell), per-axis log, colour-by-cluster or
  colour-by-source, and an optional **best-fit line** per source: **linear** (`y = m·x + b`) or
  **power law (log-log)** (`y = a·x^b`), with **R²** and `n`. The same confirmation applies —
  pick the family, then press **Apply fit**. The printed equation is converted to
  the **axes' own display units** and names them — `y = 2.5·x + 5   (x in ms, y in pA)` — so
  plugging a value read off the axis into it gives the right answer; the fit itself still runs on
  the stored seconds. Two degenerate cases are called out rather than printed bare: a fit through
  two points reports `R² = 1.000` as arithmetic and not evidence (a line has two free parameters, so
  there are no residual degrees of freedom left), and a flat response reads
  `R² undefined (y does not vary)` instead of `nan`. In a log-log fit, points with `x ≤ 0`, `y ≤ 0`
  or a non-finite value have no logarithm; they are excluded and the count is said in **Details**.
  Click a point to select that exact source row in the event table and focus its span on the trace.
  Ctrl, Command, or Shift-click adds/removes points without losing the multi-row selection. The
  handoff preserves the plotted recording and detector identity, so two detector results from the
  same channel cannot send you to one another's table. Manual-measurement points remain visible but
  correctly report that they are not detector-table rows.
- **KDE (density)** — 2-D kernel-density contours of any two numeric columns; one contour set per
  ticked source, in that source's colour, on shared axes. It is a **plot type here beside the others**,
  with the same source overlay, styling and **Export current figure…** as the rest of the window — not a separate
  surface. It defaults to the signature axes, `dwell_s` (log x) against `frac_depth`, and a
  **Contours** spinbox sets the lines per source. Each source is contoured against its **own** peak
  density, so a rare population keeps its shape beside an abundant one. It needs at least 5 usable
  points per source; anything dropped is disclosed in **Details**, along with each source's bandwidth
  factor. (**File ▸ Export ▸ Export density figure…** is still the separate publication export — the same
  view with marginal distributions, written as PNG + PDF + a CSV of the plotted points.)
- **Event-count heatmap** — any two numeric columns binned into a two-dimensional grid of **event
  counts**, coloured by count, with a colour bar labelled *Event count*. It uses the same binning
  as the heatmap in **Analysis ▸ Event waveforms…**, so their counts agree bin for bin on the same
  events. The September coordinate caveat applies to historical captures; the November 3
  asymmetric-bin gate is described in §14. **Export plot data** writes this heatmap's cells,
  with their edges and counts, as numbers. **Bins** sets the cells per axis (40 × 40 by default), each axis spans the source's own
  minimum to maximum, and **Log x** (on by default) and **Log y** space the bins evenly in log10.
  Rows that are not finite, or not positive on a log axis, are dropped and counted in **Details**.
  Declared time axes display **ms**. It shows **one source at a time:
  the first ticked source**, which the title names; Details says how many other ticked sources are
  not drawn. The colours are counts, not a density and not smoothed — use **KDE (density)** for a
  smoothed estimate. **Details** carries the same comparability and amplitude warnings that
  Scatter gives for the same two columns, judged for the drawn source. The **Heatmap colormap** in
  **Format ▸ Colour map** recolours it without re-binning or moving your zoom; the colour bar has no
  colormap menu of its own. A configuration file naming a colormap this build does not offer opens
  in viridis, and the import note names it among the settings not taken. Lasso and point-click
  selection are not available on a heatmap, because it has no points.
- **PCA** — projects a chosen feature set to two components, coloured by cluster (with a legend),
  and shows the explained variance. Its points have the same click-to-event handoff as Scatter,
  including the exact kept-row mapping after non-finite rows are removed.

### Clustering

Pick a **feature set** (the **Features** checklist: tick at least two; **Default** picks the
preferred measurements the table has; the row identifiers `event_id`, `start_idx` and `end_idx` are
offered last under *Identifiers* and never by Default), choose **GMM** or **k-means**, set `k`
(fixed, or **Auto (BIC)** for GMM), and **Run clustering**. The scatter, the PCA **and the
histogram** recolour by cluster — the histogram draws one curve per cluster over shared bins, so you
can finally see the two populations' dwell distributions apart — and a summary shows the cluster
count, sizes, and per-feature means. This is the standard "how many populations are in my data"
tool. Clustering runs on the **first ticked** source.

### Styling & axes

- **Time unit** — fixed **ms** presentation for declared time columns (`dwell_s`,
  `rise_s`, `fall_s`, `t_start_s`, `t_end_s`). Current inputs/readouts use ms; the data, and every
  fit computed on it, stay in seconds, so the unit does not move the dwell fit's limits.
  Every parameter the window prints — τ, the mixture's μ, their confidence intervals, the
  truncation notes — is shown in the unit the axis is showing; a parameter that is not a time (a
  gamma's dimensionless shape `k`, a depth in pA) is shown in its own. The **Fit range** boxes are
  read in the axis unit too. Axis-range entries follow their displayed unit labels.
- **Axis range** (**Format ▸ X axis / Y axis**) — type explicit X/Y limits in the displayed units (stored in data units and converted to log internally on a log axis)
  that persist across redraws, until the plot type or the axis's column changes (*What a change
  puts back to automatic*, below); **Auto** releases them. The plot is also mouse zoom/pan-able.
- **Format** — choose Title or an axis Label to edit its words (empty = automatic, shown
  as the placeholder; one space hides the label). Choose Figure for the font (a short list, under
  **Figure fonts** in §10), text sizes, data and fit colours, marker size, line width, grid and
  background. The Event-count heatmap palette is under Colour map. An empty Title, X label or Y label box uses the
  automatic label, in every plot window; type a single space to show no label, and a hidden title
  leaves no gap above the plot. These controls, legend edits and fit-decoration toggles update the
  existing picture without recalculating bins, KDE, PCA or fits, collecting source data, or
  resetting manual zoom. Appearance-only Undo/Redo has the same guarantee. Pending analytical
  changes stay pending until **Update plot**. Which numbers the fit label shows is
  chosen in **Format ▸ Fit label ▸ Numbers** (below); element style controls have no switch for
  them, except that **Residual strip** in **Data & analysis ▸ Fit display** also adds the strip's
  χ²/dof after the equation.
  There is no Title weight box, because the title's bold and italic are its **Text style…**.
- **Text in the figure** — double-click a title, axis label, legend entry, the fit label or the
  *below detection limit* words to retype it in place (Return keeps it, Esc cancels; Return with
  nothing changed changes nothing), and right-click it for **Text style…** (font, size, bold, italic,
  colour, title alignment) or, on an axis, **Axis properties…**. Right-click the tick numbers for
  their own **Text style…** (font, size, bold, italic and colour of the tick labels) and **Axis
  properties…**; while an axis label is hidden, that menu offers **Show label**. When a plot's title
  is empty (I-V and Voltage dependence have none by default) or hidden, right-click an empty part of
  the plot and choose **Add title…** to type one in place; a hidden title with automatic text also
  offers **Show title**. Where the views share one title (Noise, Event waveforms, Subpopulations) the
  entry reads **Add title (this view)…** (**Add title (both figures)…** in Subpopulations, which shows
  two): the title you type replaces the automatic title of the figure or figures on screen and goes
  back to automatic when the view changes (see *When a figure's quantity changes*, below).
  Each change is one Undo step. Typed text is shown literally (`I < 5 pA & τ > 1 ms` stays as
  typed); write `x_{0}` for a subscript and `x^{2}` for a superscript (in the title, axis labels and
  legend entries of Comparison figures and of the study and report figure editors too: there the
  scripts are text in the SVG and the PDF, and a `$`, `%`, lone `_` or `^`, brace or backslash is
  still drawn as typed; a line with a script that also holds a character that neither its font nor
  the fonts that come with NanoScope can draw, such as a Chinese character beside Arial, is shown as
  typed, `_{…}` and all, and so are the other lines of that label). In Distributions a legend
  entry is named after its source: renaming a source's row, or double-clicking its fit's row (*Apo
  fit (exponential)*), renames the source, and the legend, the fit's row, the fit label and the
  Sources list all follow. **Text style…** and **Hide entry** act on the one row you clicked; a
  one-source fit row (*fit (exponential)*) names no source, so a double-click opens Text style…, and
  the KDE and cluster rows can be styled or hidden but not renamed. The *below detection limit* words
  can be retyped, styled or hidden; the dashed line and the shading stay, and while the words are
  hidden a right-click on the plot offers **Show detection-limit label**. In Distributions a range
  typed in Axis properties is the same pin as the Axis range boxes (it fills them), and Log uses the
  page's own Log box; pressing OK without changing anything changes nothing.
- **Fit label** — when a fit is applied its result is shown in the fit label, top-left: one line
  per source, in the source's colour, prefixed with its legend name (drawn as the legend draws it,
  so `_{…}` and `^{…}` are sub- and superscripts there too). Drag it anywhere (the position
  is saved with the plot). Double-click it to write your own words around the live tokens
  `{equation}` `{r2}` `{n}` `{ci}` `{bic}` `{ks}` `{source}`; the numbers always come from the current
  fit. **Format ▸ Fit label** chooses the numbers, size, colour and position,
  or **In legend instead**. Its **Numbers** row ticks Equation, R², n, CI, BIC and KS, with Equation,
  R² and n ticked on a new label; in the automatic text a number the fit does not have is left out,
  and where your own wording names it a dash is drawn. A refusal such as *R² undefined (y does not
  vary)* or *exact by construction* is printed whenever R² is ticked or `{r2}` is in your words, at
  the end of the label or where `{r2}` stands; with R² unticked and no `{r2}` in your words the
  label says nothing about R², and Details still says. **KS** adds the numerical statistic only:
  the verdict and warnings stay in Details and the figure bundle, never on the plot. Scatter
  (linear, power law) and histogram fits are reported here, never in the title.
- **Files from earlier builds** open with the figure they had, with the two differences named below.
  A project, Distributions template or plot configuration file saved while Distributions still had
  **Fit values on plot**, **R² on figure**, **KS statistic on figure** and **Title weight** takes
  its label's numbers from them. A label with nothing of its own saved (never dragged, retyped or
  changed in the **Fit label** group) shows Equation, R² and n, plus BIC and KS if **Fit values on
  plot** was ticked; any other label keeps the numbers it had, whatever **Fit values on plot** said.
  R² is then left out if **R² on figure** was unticked and KS if **KS statistic on figure** was
  unticked, and where your own wording names `{r2}` or `{ks}` for a switch that was unticked, a dash
  is drawn there, as it was. **Title weight**'s Bold and Italic become the title's bold and italic,
  each wherever the title's Text style has not set that one itself. The two differences: a file that
  had **R² on figure** unticked shows no R² refusal tag on the label (it makes no claim about R² any
  more; Details still carries it), and Details' summary line of a scatter fit always carries R² (it
  left it out while that box was unticked). This build writes none of the old settings itself: a
  page it saves after an edit holds none of them. New project saves use version 13 (§11c). A
  project saved again with no edit to the page, and an older Distributions template stored on this
  computer, are carried into the project as they were; they open the same way.
- **Presets and templates** — an appearance preset keeps a look (fonts, sizes, colours, styles),
  never the wording: applying one keeps your title and labels, and a dragged caption where it is. A
  window template keeps titles, axis labels, text styles, the detection-limit wording and a
  dragged caption's place, but not legend names or legend-row styles.
- **Legend** — a **Show legend** toggle, a **Legend position** (upper right, the default, / upper
  left / lower right / lower left; the legend is drawn over the data, so move it off whichever
  quadrant your points occupy), a legend font size and a **(n = …)** toggle. The legend **labels are
  editable**: double-click a row in the source list (or the legend row in the figure) and type, and
  that series is renamed everywhere it is named — legend, fit lines, Details and the fit label. The real name is kept underneath, so
  clearing the edit back to empty restores it rather than legending a blank.
  Highlight that source and choose **Save name as project default** to reuse its edited name in
  newly generated figures. **Project source color…** saves its identity color for subsequent
  source-colored plots; press **Plot/Generate** explicitly to use it. The current frozen picture,
  single-series data color, fit color and cluster palette are not silently recolored.
- **What a change puts back to automatic** — changing the **plot type** or a **column** puts the
  Title, X label, Y label and the fit label's wording back to automatic, and an axis whose column
  moved loses its typed range (a change of plot type moves both axes). While **Normalize** is
  *density* a new column moves the Y axis too, since its unit is the column's. Picking another
  **Normalize** (count, density, probability per bin) is a change of what the Y axis counts: it does
  the same, with the Y range, in the step of the pick (the density that ticking a second source
  switches to by itself keeps the words and the range). On the PCA page the **Features** you tick
  are its columns: another set does the same on both axes (PC1 and PC2 are other combinations of
  other columns), while on any other plot type that list is a clustering setting and takes nothing.
  Applying a different fit (another model, another fixed number of components for a mixture, or Auto
  (BIC) switched on or off for one) puts only the fit label's wording back, and leaves the Title,
  axis labels and ranges as they are; the first fit applied after *none* keeps wording you typed
  ahead of it. The look stays: fonts, sizes, colours, text styles, the legend, and the fit label's
  numbers, position, size and colour. The reset is part of the same **Configuration** Undo step as
  the change that caused it, and the status line names what was reset, words and ranges alike
  (*Title, X range and Y range reset: the plot is now set to show the scatter of ycol against
  xcol.*) for ten seconds. A later change of plot type, column, Normalize or applied fit that finds
  nothing typed and no range set takes that sentence off the status line; the first fit applied
  after *none* resets nothing and leaves it. The sentence also comes off when a word or range it
  names is typed or set again, as by the **Undo** that brings them back. Migrating a legacy time
  display to ms keeps the words, and so do ticking another source and a refresh, unless a ticked source then lacks
  the plotted column: the column boxes offer only the columns every ticked source has, so the column
  moves on its own and the words and the range go as they do for a pick (the manual-measurement
  table has no `depth_pA`, so ticking it beside a detection table moves the column of a `depth_pA`
  plot). Recalling a template installs the title, labels and fit wording it was saved with (none, if
  it was saved without) in place of the ones typed, and **Undo** and **Redo** step the whole
  configuration, the plot type and the words together; neither runs the rule.
- **Export ▾** keeps the outputs together: **Export current figure…** writes the live plot as PNG, SVG, or
  vector PDF; **Export plot data…** writes the exact plotted values as CSV (a KDE overlay as
  `kde` rows in the bars' y quantity, named for the series it smooths; a heatmap as one `cell` row
  per bin with its x and y edges and its count, empty bins included); and **Export
  configuration JSON…** saves the reproducible plot recipe. Figure export opens a shared format/size
  dialog first: choose native size or physical dimensions in mm/in, optionally lock the aspect
  ratio, and set PNG resolution. A frozen graphical preview shows the current figure. If a residual
  panel is displayed, explicitly tick **Include residual panel** to place it beneath the fitted
  plot; it is excluded by default. Physical dimensions apply to all three formats. Single- and
  double-column presets use the figure’s pinned style and show the actual width and style name.
  Figures without a style use the built-in reference columns (currently 89/183 mm). Edit column
  widths in the style editor; these are starting widths, not promises of journal compliance.
  At a physical size, **Print check** estimates the smallest measurable text and scalable stroke
  in points. Expand its details before relying on the estimate: outlined text, embedded images,
  nested panels and cosmetic strokes may need manual inspection. The default 8 pt / 0.5 pt targets
  are editable preferences, not journal rules. **Enlarge to measured targets** enlarges the whole
  frozen canvas, preserving its aspect ratio; it does not independently reflow fonts at a fixed
  column width. For a fixed width, increase typography in Format and capture/export again.
  **Approximate print-size preview…** uses the screen's reported resolution; it is uncalibrated,
  not a physical ruler. PNG DPI improves raster sampling, not the physical size of text.
- **Configuration history** (the common toolbar) — **Undo** / **Redo** step the whole plot recipe,
  appearance included, back and forward, 200 steps deep; ⌘Z / ⇧⌘Z do the same in this page. This
  history is the page's own and Edit ▸ Undo never reaches it. It starts when a project is opened,
  at the state the project was saved in, so the first change after opening is undone back to that
  state (the words and the look it was saved with), and **Undo** with nothing changed does nothing.
  An **Undo** or **Redo** is a change to the project like the step it takes back: it marks the
  project unsaved, and a project saved after it holds what is on screen. In **Data & analysis ▸
  Recipes**, **Template:** recalls a saved plot
  template — plot type, columns, fit recipe, axes and style at once, leaving your ticked sources
  alone — and **Save as…**, **Rename** and **Delete** manage them. **Delete** asks first and names
  the template, with **Cancel** as the default. A template is a preference kept on this computer, so
  Edit ▸ Undo does not reach it — in this window that key belongs to the plot's own history — but
  **Undo delete**, beside these buttons, puts back the last template or appearance preset a Save,
  Rename or Delete replaced or forgot, one deep and only until NanoScope closes. A project saved
  earlier keeps its own copy (§11c).

### Nonlinear curve fitting: Gaussian peaks and logistic models

Choose **Scatter** in Distributions, or open **Voltage dependence**, then press
**Curve fit…** in **Data & analysis** (the **Fit** group in Voltage dependence).
Select one plotted source and a model. This fits a continuous X–Y relationship;
histogram Gaussian mixtures fit the distribution of event values. The nearby
**Quick fit** selector is a separate, simpler fit control.

Available curve models are straight line, Gaussian peak with baseline, single and
double exponential with baseline, power law, four-parameter logistic (4PL),
five-parameter logistic (5PL), Hill, Boltzmann sigmoid, stretched exponential,
Lorentzian, Voigt and a custom equation. The dialog displays each model's equation
and parameter convention. Gaussian sigma is standard deviation; the Voigt peak is
height-normalized. In 5PL the midpoint scale is not generally EC50 when asymmetry differs
from one. Use a Boltzmann voltage sigmoid for signed voltage; positive-dose Hill/logistic
models have a different domain.

1. Review **Source**, **Model**, the equation, and the X/Y quantity names and **units
   shown in the dialog**. Parameters and **Fit x range** use those storage units,
   including seconds for stored time, even when the parent figure displays milliseconds.
   **Draft data** shows the observations for the proposed fit.
2. Expand **Advanced: starts, constraints and loss**. **Estimate starts** estimates
   free starting values inside your current bounds; it preserves fixed values and
   constraints. **Reset constraints** restores model bounds and releases fixed
   parameters while preserving the current starting values. Edit **Start**, **Lower**,
   **Upper** and **Fixed** deliberately. The **Unit** column identifies each parameter's
   unit. A custom equation uses `x` and the listed parameter names; arithmetic and the
   named mathematical functions are supported, without Python statements or file access.
3. Optionally restrict **Fit x range**. Choose **Error weights**: uniform errors or a
   measurement-standard-deviation column for weights of 1/sigma². Under **Loss**, select
   **Least squares**, **Robust soft L1** or **Robust Huber**. **Robust scale** is automatic
   or a positive value in response units, or sigma units when weighted.
4. Press **Fit**. **Cancel fit** stops the attempt and preserves the previous completed
   result. On **Last completed fit**, check the source/model identity, curve,
   raw-response residuals, metrics and parameter table. Expand **Detailed diagnostics**
   for the full report. An estimate or high R² alone does not establish a suitable model.
5. Press **Apply to figure** to attach a successful fit matching the current draft.
   Editing the draft keeps the previous result on **Last completed fit**, but disables
   Apply until a matching fit succeeds. **Remove applied fit** removes the figure's
   overlay; it does not alter the original observations.
6. **Export last completed fit…** writes that identified completed result as a JSON
   fit record or CSV observations, predictions, residuals and sampled bands. It exports
   the original source, model and settings of that result, even if a newer draft is
   visible. Draft edits are not exported. Save the project after applying the fit to
   retain its settings and evaluated outputs. Reopening restores those outputs without
   running the optimizer. Changing the source or plotted coordinates invalidates the
   old overlay.

All these curve models minimize residuals in the original response space. The Scatter
**Quick fit** power-law option fits log10–log10 values, and the Voltage dependence
**Quick fit** exponential option fits log-response values; their R² describes that
transformed space. These objectives can return different parameters on the same noisy
observations.

Intervals are local linearized approximations; bands are pointwise rather than
simultaneous. Robust fits and poorly identified/boundary-constrained fits withhold
conventional symmetric intervals. Supplied sigma is treated as known uncertainty;
weighted prediction bands interpolate sigma across the fitted range. Residual
structure, limited range and missing plateaus can make a smooth curve scientifically
unconvincing. The solver refuses insufficient free-parameter observations: three
apo-ferritin voltage summaries cannot identify an unconstrained 4PL or 5PL fit.
Shared-parameter fitting across several sources is not offered by this dialog.

### Distribution-fit reliability and saved diagnostics

Histogram likelihood fits retain detector truncation. Explicit Gaussian fit-range
bounds now use a conditional Gaussian-mixture likelihood; the detector depth-floor
advisory alone does not assume a uniform detection threshold. Exponential-mixture
weak-component warnings count expected observed events after selection.

The CDF diagnostic uses the declared observable support, including tails outside
observed minima/maxima. Its comparison threshold is a descriptive reference, **not a
calibrated fitted-model hypothesis test or p-value**. A smaller BIC ranks models on
identical observations and support; it does not establish model adequacy. Historical
screenshots and quoted outputs elsewhere in this manual retain their original dates;
their older “KS rejected (1%)” or “far beyond chance” wording is superseded by this
qualification and the current CDF mismatch label.

Confidence-band and residual geometry now survive saving/reopening, with stored fit
uncertainty. The Inspector's dwell/depth Fit action runs in a cancellable background
worker and discards an answer if its events or calibration changed during the run.
I-V details and CSV include Student-t OLS intervals when residual degrees of freedom
exist; these assume independent constant-variance current errors.

### A consistent plotting workflow

In-figure editing works the same in every plot window: double-click to edit, right-click for
styles, one Undo step per change. In I-V and Voltage dependence the fit result is shown in the fit
label, not the title; Voltage dependence adds a caption saying what was pooled, which you can drag
(one Undo step; its position is saved with the plot, as the fit label's is), double-click to
retype, or hide with a single space. Voltage axes read in mV. So do the fit numbers beside them: a
Voltage dependence slope is per mV with the metric's unit (*slope = −0.07331 Hz/mV*) and V₀ is in
mV; I-V's G is in nS, which is the slope in pA per mV, and a slope it prints without nS says *…/V*.
**Export data (CSV)** keeps each fit's parameters in volts, like its voltage_V column, and names
their units. In I-V, Voltage dependence, Noise, Event waveforms and Distribution summaries a range
typed in Axis properties stays the view after a redraw (Refresh, Generate, a new setting, a tab
switch), until the axis comes to show another quantity (*When a figure's quantity changes*, below);
an appearance change keeps a zoom you made by hand. In Noise, Event waveforms and
Subpopulations that range belongs to the view whose axis you typed it on: the other views keep
framing their own data, and their Axis properties show Auto. A range saved by an earlier build with
no view is the PSD's in Noise and the Event-count map's in Event waveforms (the view each opens on),
and the scatter's in Subpopulations. In Distribution
summaries a range belongs to what the axes show: ECDF and Survival share theirs, and Box and Violin
theirs, so changing **Type** between the two pairs and pressing **Generate** starts on the page's
own framing (Reset view returns there too), and changing back brings the range back (a new
**Measurement** is the value axis changing, and takes the value range of both pairs); a range saved
by an earlier build is ECDF and Survival's. Window templates keep each view's range, as they keep a
one-view page's; presets keep no range. In I-V and Voltage dependence, with
nothing to plot, the page's message stays in view whatever the range. Log in Axis
properties is the window's own log control (Log y in Voltage dependence, Log-log or Log frequency
in Noise, Log x / Log y on the Event-count map) — an analysis setting, not an appearance: in Voltage
dependence a value at or below zero leaves the plot and the fit while Log y is on, so ⌘Z does not
turn it off; untick it to go back. Where a window has none, the box is greyed with the reason. On
the Event-count map, whose axes hold log10 values while Log x or Log y is ticked, a range typed in
the same dialog as the Log scale change is kept, and ticking the Analysis box takes the range of
its axis (*When a figure's quantity changes*, below). A range the dialog hands back as it
opened (the pinned one, or the one the view shows when you untick Auto and leave the boxes alone)
is carried across to the units the axis is about to have, log10 of it when Log scale is ticked and
ten to the power when it is unticked, so the map keeps its frame instead of going blank; the major
tick spacing the dialog opened with, which does not carry across, goes (one you type in the same
dialog is kept, as a range is), and so does a range that cannot be (a minimum at or below zero
cannot be logged). In Noise, Event waveforms and Subpopulations
the views share one X and one Y label, so rename it in the corresponding Format axis Label panel;
on the figure it takes a text style, and Axis properties shows it read-only. In Distribution
summaries, renaming a legend entry in the figure sets that figure's local source display label
as one Undo step (Reset figure leaves the name alone). **Ctrl/⌘1** opens **Data &
analysis** and **Ctrl/⌘2** opens **Format** for the page in front. **Ctrl/⌘Return** (or keypad Enter)
commits the field you are typing in and runs **Update plot**. Ctrl/⌘3 and Ctrl/⌘4 have no hosted action.

The right inspector replaces the hosted pages' Section dropdowns and stacked control bands.
Its width, visibility, tab and each group's expanded state are remembered on this computer.
On a fresh page the first two **Data & analysis** groups are open; later groups start collapsed.
The toolbar stays reachable while the inspector is hidden. Standalone legacy windows retain their
page-specific controls. In the scientific descriptions below, **Generate**, **Plot / Apply** and
**Apply fit** name the existing commit operations; on a hosted page invoke them with **Update plot**.

| Page | Data & analysis groups | Update plot and pending count |
| --- | --- | --- |
| Distributions | Sources, Plot, Fit display, Groups, Import plot settings | Commits the full pending recipe once; counts independent pending reasons plus a proposed fit, or 1 before the first plot |
| Distribution summaries / Comparison figures | Sources, Plot | Generates the chosen figure; counts draft choices differing from the displayed result, with 1 before generation or when stale |
| Voltage dependence | Sources, Plot, Fit | Applies a waiting fit without gathering again; otherwise refreshes the points. A waiting fit counts as 1 |
| I-V / conductance | Estimator | Refreshes the observations and fit; no pending count, and disabled while gathering |
| Event waveforms | Sources, Plot · Event-count map or Plot · Ensemble | Commits pending analytical choices against the figure's bound events; appearance and existing-view navigation stay immediate |
| Noise spectrum | Sources, View, Estimator | Commits pending source, Signal (raw or processed, §11), range, estimator and view choices using the figure's own source binding. A Preprocess chain edited after a processed result counts as 1 (its Normalize settings excepted) |
| Subpopulations | Sources, View, Report | Recomputes the pinned detection with model-search defaults; a curation-change notice counts as 1. A missing or mismatched source is refused |

**Format** shows an element list above one properties panel: **Figure**, **Title**, **X axis**
and **Y axis** (with **Label** and **Numbers**), **Legend** and its entries, **Series**, **Fit label**,
**Caption** and other elements available in the current view. Colour map appears for a view that
uses one. Comparison/Study matplotlib views expose their supported text, axis and series targets
through the same Format controls; unsupported properties are disabled explicitly.

Single-click text on an editable figure to select it, open Format and show its floating mini
toolbar: font, size, bold, italic, colour, title alignment and **Edit text**. A list pick selects
without changing tabs; select series from that list. Click empty plot to deselect; panning preserves
the selection. Double-click editing and right-click menus still work. Selection outlines and the
mini toolbar never appear in exported artwork. **Figure font** in an element's font box follows
the figure; a named font overrides it. **● set here** clears just that property's override when
clicked; **from figure** links to the inherited setting, and **default** identifies an unset value.

**Reset element** clears that element's styles and keeps its words. On an axis it also returns
range and major tick spacing to Auto, in the same Undo step. **Reset look** on Figure returns the
look and element styles to defaults while preserving words, axis ranges, annotation positions and
legend names. **Copy format** / **Paste format** transfer compatible looks, never wording or axis
geometry; a Figure paste preserves the destination fit label's own settings. The axis panels show
range, Auto, major tick spacing and units. Their read-only **Log** indicator links to the owning
Data & analysis control. A run of size clicks is one Undo step; leaving the size box ends the run.

**Style ▾** has **This figure**, **Selected figures** and **All live figures** scopes, with
**Built in**, **Project styles** and **On this computer** sections. It applies one Undo step per
figure, including dormant records. **All live figures** also includes open retained Study/Report
figure editors; **Selected figures** uses the live rows selected in Figures. Frozen Snapshots and
compositions are excluded. Each figure pins a
style revision and a portable snapshot. Editing a style creates a new revision; existing figures
remain pinned until explicitly restyled. **Project default for new figures** supplies plain New
figures, while Duplicate preserves its source and From recipe carries the recipe's look.

**Save this figure's look as…** / **Manage saved looks…** manage project definitions. The explicit
**Save this figure's look on this computer…** / **Manage styles on this computer…** routes manage
local reusable styles. Neither saves scientific settings or wording. **Keep text styles I set by
hand** is on by default. **Undo style on N figures** lasts only while the affected histories remain
at the batch result. The toolbar shows pinned name/revision and a dot for local look overrides.

The editor includes text roles and panel-letter size, fractional line/marker sizes, grid, frame,
palette, optional physical canvas width/height and single/double-column presets. Its labelled
synthetic preview does not analyze project data. Palette defaults preserve source/category identity
colors and explicit overrides. Undefined canvas dimensions retain native size; one defined dimension
keeps the captured aspect, and two define the export canvas. These are export defaults, not a
scientific redraw or a verified publisher requirement.

**Format ▸ Series** lists individual series with stable identities. Supported per-series color,
line width, marker size and visibility are figure-owned edits. Hidden series remain in the data.
**Project Sources…** opens the central display-name/color table using exact existing source IDs,
without gathering inputs. Figure-local names/colors take precedence; frozen Snapshots stay unchanged.
Use Format/on-canvas legend editing for a figure-local name and its Series controls for a local
colour. These edits participate in the figure's Undo history. Study/Report editors use the same
Format controls, and their style menus include computer styles as well as built-ins and project styles.

**Reset figure** puts the title, axis labels, fit-label wording, any caption or other annotation
text you typed (Voltage dependence's caption, for one) and the look (fonts, sizes, colours, element
styles) back to the plot's defaults as one Undo step, and ⌘Z brings them back. In a project the look goes back to the style the figure is bound to (the project's default when the figure was made, or the one you chose in **Style ▾**), as **Reset look** returns it; a figure with no style (made from a recipe, or from an older project) is bound to the project's default style first, as a new figure is, and takes that style's look. Distributions keeps its **Font size (body)** either way (see below). **Reset figure** is in the page
toolbar's **Update plot ▾** menu regardless of the inspector tab. Study/Report editors offer
**Reset all figure styling** in **Study details** or **Figure details**. It leaves the data, fits and analysis settings alone. On every page that has
Axis properties except Distributions, a range or tick spacing typed there goes with the look, and
the button's tool tip says so. Event waveforms keeps its **Event-count heatmap colormap**, and Noise
spectrum its **Spectrogram colormap** and **colour limits**; these are not part of the shared look.
**Build 45.37.98 limitation:** Event waveforms > Event-count heatmap currently shows an empty
**Format ▸ Colour map** panel, so its palette cannot be changed through that hosted panel.
The separate Distributions **Heatmap colormap** control works. This limitation does not
change the computed event-count matrix. Noise uses its own supported Colour map controls. Distributions keeps its range in the same Axis range store, edited through **Format ▸ X axis /
Y axis** (or Axis properties); Reset figure leaves it, and leaves **Font size (body)**, the legend's position, entries and (n = …)
switch, source names, **Confidence band**, **Residual strip**, **Provenance caption** and **Heatmap
colormap** as well; there it returns the fit label's numbers to Equation, R² and n and the title's
bold and italic to plain. Appearance used by a figure is saved in its project, and a saved project
also carries a copy of your presets and templates (§11c).

**Recipes keep analytical settings and appearance.** In Figures, use **Export ▾ > Save as recipe… /
Manage recipes…**, then **New ▾ > From recipe…** for an independent figure. Legacy standalone editors
may retain their template combo and Save/Rename/Delete controls. Recipes do not copy source bindings
or results; Noise recordings and time spans and per-source colours are not transferable template inputs.
Inspect the new figure's sources and pending state before updating. The following table describes the
settings kept and the hosted editor's commit behavior when those settings are recalled.

| Page | A template keeps | Recalling it |
| --- | --- | --- |
| Distribution summaries | Measurement, summary type, violin grid points, accepted-only, appearance | A draft, marked unapplied, until **Update plot** |
| Comparison figures | Figure type, measurements, pair features, bins, columns, layout, log axes, box, accepted-only, appearance | A draft, marked unapplied, until **Update plot** |
| Voltage dependence | Metric, chosen fit, \|V\|, log y, accepted-only, appearance | The fit arrives selected and waits for **Apply fit**. A changed metric or accepted-only re-gathers the points, as picking it does |
| Noise spectrum | The Signal choice (a template without it leaves the page's choice as it is), Welch length, window and overlap, PSD/ASD, log axes, RMS band, the view shown and its options (the spectrogram's colour limits and log-frequency axis included), style, appearance | Analytical choices, including the Signal choice and the selected view, wait for **Update plot**; spectral colormap, levels and log-frequency formatting restyle immediately |
| Event waveforms | Heatmap metrics, log axes, bins and colormap; ensemble normalisation, alignment (extremum included), points, padding, Events subset and band; the view shown; appearance | Metrics, bins, normalization, alignment, subset, points, padding and band wait for **Update plot**; colormap and title formatting, and navigation between existing views, remain immediate |

In standalone legacy Noise/Event windows, template recall retains the original immediate behavior.
A recall otherwise follows the same commit rules as changing those controls by hand. A template that matches
the page's analysis settings, and differs only in appearance or style, keeps your zoom and
recomputes nothing; in Distribution summaries and Comparison figures it does not mark the figure
unapplied. A recalled template's appearance is one step of that plot's appearance Undo.
**Rename** moves the saved settings unchanged; it does not re-save what is on screen. **Delete** asks first and names
the template, with **Cancel** as the default. A template saved by a newer NanoScope is refused with
its version, and nothing changes. I-V / conductance has no template: its only settings are
appearance, which a preset keeps.

**Each plot keeps its own appearance Undo.** Event waveforms, Noise spectrum, I-V / conductance,
Voltage dependence, Distribution summaries, Comparison figures, Subpopulations and the study figure
editor (**Style selected figure…**, §1) have **Undo** and **Redo**: in the common toolbar for
Explorer pages, and in the retained Study/Report editor's Figure toolbar. ⌘Z / ⇧⌘Z do
the same whenever the page is in front, whatever its inspector shows, so an edit made in the figure can be undone from the keyboard; in the Analysis Explorer only
the page in front answers. A text box you are typing in keeps ⌘Z for its typing; with nothing typed in it, ⌘Z
undoes the plot's last change. Every change is a step — an edit, a preset, a saved appearance, a
colour, Reset — and edits less than 700 ms apart, such as the keystrokes of one size, make one; the
buttons' tooltips name the step (*Undo: title size 12 → 14 pt*). Each plot keeps 200 steps, and once
older ones have been dropped the Undo tooltip says how many. The history is the plot's own: Edit ▸
Undo never reaches a plot, and a plot's ⌘Z never reaches an event table or a setting. It ends when
the figure is replaced from outside — a project opened, a saved state restored, or **Reset all
figure styling** in the study figure editor. Distributions has no second one: its **Configuration**
Undo already covers its appearance.

**When a figure's quantity changes, the words you typed go back to automatic.** The Title, X label,
Y label and fit-label wording you typed belong to what the figure showed when you typed them. When
the figure comes to show something else, they are put back to automatic as one step of that plot's
own Undo, and its status line names only what was reset (*Title and Y label reset: the plot now
shows median depth.*). So does the range pinned in **Axis properties** on each axis whose quantity
moved, with the major tick spacing typed beside it (*range* below means both): a Y range pinned
for the capture rate in Hz frames nothing over median depths in pA. It goes in the same Undo step,
and the sentence names it after the words (*Title, Y label and Y range reset: the plot now shows
median depth.*); the range of an axis whose quantity did not move stays, and so does another view's
unless its axis shows the same quantity (the two pairs of Distribution summaries, below). The
sentence names a major tick spacing apart from the range (*Y range and Y major tick reset: …*, or *Y
major tick reset: …* when only a spacing was typed). A figure with no typed words records no step
and says nothing, unless a range is pinned on an axis that moved (it takes that range alone, and
says so); and when the status line still shows the sentence of an earlier change, that sentence is
removed, because the figure has moved on since and it may name a quantity the plot no longer shows
(any other message on the status bar stays). The sentence also stands only while it is true. It says
that what it names is automatic, so it comes off the status line (or, in Subpopulations and
Comparison figures, off the line it stands on) as soon as one of those words or ranges is typed or
pinned again: the **Undo** of the reset, which brings them back, a title or label typed since, a
range pinned again. A change of look, **Reset figure** and its **Undo** and **Redo** leave it, since
nothing it names is typed or pinned then; **Redo** takes the words and ranges away again without
bringing the sentence back. A title or label you hid, with **Hide title** or a single space in its
box, counts as typed and goes back to automatic too: the window's automatic title or label comes
back if it draws one (Voltage dependence and Subpopulations draw no automatic title, so a hidden
title coming back shows nothing there; the step and the sentence are the only sign). What counts:

- **Voltage dependence:** the **Metric**, which is the Y axis (the X axis is voltage whatever the
  metric, so its range stays); and the applied fit, when **Apply fit** replaces one
  trend with another or takes the fit away, which puts back only the fit label's wording (the
  first fit applied after *none* keeps wording you typed ahead of it); no axis moves with it, so
  both ranges stay. Ticking or clearing **|V|** changes the X axis between the signed voltage and
  its magnitude, so it takes the X range (a range pinned in signed millivolts frames nothing over
  magnitudes), in the same step and with a sentence (*X range reset: the plot now shows capture
  rate against |V|.*); the words and the Y range stay. **Log y** is a real log axis, whose range
  is typed in the units it shows, so it keeps both ranges.
- **Distribution summaries** and **Comparison figures:** the measurement, summary or figure type
  (and in Comparison the X, Y or pair features), when **Generate** commits it. Until then the figure
  on screen is the old one and keeps its words. In Distribution summaries a new measurement is the
  value axis changing, which is X in ECDF and Survival and Y in Box and Violin: it takes the value
  range pinned in both pairs (the sentence says *value range* once), and leaves the ECDF's and
  Survival's fraction axis alone. A new summary type takes no range: each pair keeps its own, and
  the one you leave is waiting when you come back. Comparison figures expose supported axis
  properties through Format; changing the plotted quantity releases the affected saved range.
- **Event waveforms:** **X** and **Y** of the heatmap, switching between the Event-count heatmap and
  Ensemble tabs, **Normalize time**, and **Align**. The heatmap's **X** takes the map's X range and
  its **Y** the map's Y range, **Normalize time** takes the ensemble's X range (current stays
  current), and switching tabs takes none: each view keeps its own. **Align** (start, center,
  extremum) is what t = 0 means on the ensemble's X axis once time is a duration in ms, so another
  alignment takes the words and that X range too (*…the plot now shows the ensemble with t = 0 at
  each event's deepest sample.*); while time is normalised the alignment is immaterial and the
  combo is greyed out, and setting it then takes nothing. **Log x** and **Log y** take the range of
  their own axis of the map and leave the words: with one ticked the map draws log10 values on a
  linear axis, so a range pinned over the other state frames nothing.
- **Noise:** the **Show** view, and **Amplitude spectral density** on or off. The view takes no
  range: each view keeps its own, so Spectrogram and back brings the PSD's range back. The
  amplitude spectral density changes what the PSD's Y axis shows (units²/Hz or units/√Hz), so it
  takes the PSD's Y range and leaves its frequency range.
- **Subpopulations:** the **Embedding**, which is what both axes of the scatter show, so both of
  its ranges go with the words (the waveforms' ranges stay). The sentence stays on the standing
  line under the report text until a new report is shown, the embedding changes again or a saved
  figure is restored, or until a word or range it names is typed or pinned again (the **Undo** of
  the reset); Reset figure and a change of look leave it.
- **Distributions:** the plot type, a column and the applied fit (above); the typed range of an axis
  whose column moved goes with the first two, and the sentence names it. A column also moves when
  you tick a source that lacks it, because the column boxes offer only the columns every ticked
  source has. The histogram's **Normalize** (count, density, probability per bin) is what its Y axis
  counts, so picking another takes the words and the Y range back, in the step of the pick, and the
  sentence says what the histogram is now set to show (*…the histogram of dwell_s as density, fitted
  with exponential.*). The switch to density that ticking a second source makes by itself takes
  nothing. While **Normalize** is *density* the Y axis is per the column's unit (*density (1/s)*
  over a dwell time, plain *density* over a fractional depth), so a new column takes the Y range
  too; with *count* or *probability per bin* the Y axis does not depend on the column and keeps its
  range. The **Features** ticked on the PCA page count as well: another set takes the words and both
  ranges, and the tick that changed it carries the reset in its own Undo step.
- **I-V** has no such control: it always shows open-pore current against voltage.

The look stays: fonts, sizes, colours, text styles, the legend, the ranges pinned on axes whose
quantity did not move, and the fit label's numbers, position, size and colour. A caption or other
annotation text, such as Voltage dependence's caption, is not touched by this rule (**Reset figure**
takes it back). **Undo** brings the words and the ranges back over the quantity that is on screen
and does not move the control. On the pages with an appearance Undo the Undo and Redo tooltips name
the step by what it took back (*Undo: reset title and Y label*, *Undo: reset title, Y label and Y
range*), where a real **Reset figure** reads *Undo: reset figure* because it also takes the look
back; a figure whose only customisation is typed words and ranges has nothing else for Reset figure
to take, so there the two read alike. Distributions' **Configuration** Undo names no step of any
kind: its tooltip only counts them (*Undo the last change to this plot's configuration (3 to step
back).*). **Reset figure** pressed straight after a change of quantity, on a figure with nothing
else customised, finds nothing to take back and records no step. To return to the earlier quantity
with its words, pick it first (in Distribution summaries and Comparison figures, pick it and press
**Generate**; nothing is typed any more, so that records no step) and then **Undo**; **Undo** first
and the pick after is a new change, which clears the words again. Distributions is the exception:
its **Configuration** Undo takes the plot type and the words back together, so press **Undo** alone
there (picking the earlier plot type first is a step of its own, and the words stay cleared).
Choosing another recording or ticking another source that has the plotted column, applying a preset,
a refresh of the same quantity and a figure's first draw keep the words, and so do a log axis, bin
counts, a colormap, a colour-by choice, the band, a subset of events, Welch settings, |V| and
Accepted only: they change how a quantity is drawn or which events feed it, not what is plotted. Of
these, **|V|** and the Event-count heatmap's **Log x** and **Log y** still take a range, because
they change the numbers on the axis it was typed in (both above); the words stay. Opening a project
and recalling a template do not run the rule: a project opens with the words and ranges it was saved
with, and a template installs the title, labels and wording it was saved with (none, if it was saved
without) in place of the ones typed, and the ranges it was saved with in place of the ones pinned. A
template recalled in Distribution summaries or Comparison figures brings its words with its
measurement, so the Generate that commits it keeps them; in Voltage dependence the template's fit
arrives selected, and the **Apply fit** that commits it keeps the wording that came with it. They
are kept only while the words (and, in Distribution summaries, the ranges) are still the template's:
**Undo** on the recall, a word or range typed or pinned after it, another quantity picked after it,
or saving the project and opening it again before the **Generate** or **Apply fit** makes that an
ordinary change of quantity, and they go back to automatic (one **Undo** step and the sentence, as
for any change).

**Exploring a plot: Reset view, zoom history and the pointer readout.** Distributions, Noise
spectrum, I-V / conductance, Voltage dependence, Event waveforms, Distribution summaries and
Subpopulations work the same way:

- **Reset view** (on the page status line and the right-click menu) puts the zoom and
  pan back to the plot's own framing: the fit to the data it was drawn with, the full category
  slots of a box or violin, or in Distributions your typed **Axis range**. It changes nothing
  else. It does not re-plot, restyle, change a setting or add a step to the plot's Undo. On a
  page with several views (Noise spectrum, Event waveforms) it acts on the view on screen.
  Subpopulations shows two figures at once, so it has no toolbar button: Reset view, Zoom back
  and Zoom forward are on each figure's right-click menu only.
- **Zoom back / Zoom forward** (the arrow beside Reset view, and the right-click menu) step
  through the places you zoomed or panned to, as View ▸ Zoom Back / Forward do on the trace. A
  zoom or pan made on a strip linked to the plot (Distributions' residual strip) counts too. A
  view counts once it has stayed still for a quarter of a second. Both are greyed out when there
  is nowhere to go. The history starts again when the plot is drawn anew (**Plot / Apply**,
  **Analyze / refresh**, **Generate**, another plot type, a log toggle). An appearance edit keeps
  it. It is not saved with the project, and neither ⌘Z nor Edit ▸ Undo reaches it.
- **Right-click** a plot for **Reset view**, **Zoom back**, **Zoom forward** and the page's own
  exports. It replaces pyqtgraph's generic menu, whose log, FFT and invert transforms changed the
  picture outside the plot's saved settings, and whose Export… dialog bypassed the page's export.
  The colour bars of the event-count heatmap and the spectrogram have no right-click menu: their
  colours come from the page's own colormap control, which is the one saved.
- **The status line at the bottom of the window** (in Subpopulations, the middle of the toolbar
  row) shows the values under the pointer, named as the axes are (your own axis label, if you
  typed one), in the units the axes show. On a log axis it gives the real value, not its log10.
  In Distributions it follows the displayed quantity, so a dwell axis reads in ms. Over a box
  or violin it names the source. Over Event waveforms' density map and Distributions'
  Event-count heatmap it adds the count of the cell under the pointer (*Event count N*, as the
  colour bar is labelled; over Event waveforms' map, mind the §14 caveat before reading
  coordinates), and over the spectrogram its log₁₀ PSD. On a log-frequency spectrogram it gives the true frequency and the value of the
  original frequency bin under the pointer, not of the resampled display row. On a Distributions
  Scatter or PCA it also names the nearest point within a few pixels, with its source and
  event_id (the event a click there would select). The readout is on screen only: it is never
  part of an exported figure or a Figure Library snapshot.

Warnings remain beside the figure as a short summary and count. Expand **Full details** (or
**Details — methods and provenance** in Distributions) for the complete warnings and audit text.
An **Event-count heatmap** (Event waveforms, and a plot type in Distributions) displays counts in
two-dimensional bins; **KDE probability density** is a smoothed density estimate. They are different quantities, not interchangeable names for the
same plot. Counts, probability-per-bin and density retain their existing numerical definitions.

### Figure fonts

Figure font controls offer the same four fonts, then **Other font…**: Arial, Helvetica,
Times New Roman and Courier New. The figure-level first row reads **Arial (default)**; a text
element adds **Figure font** for inheritance and names its explicit Arial choice **Arial**. The shared **Font** row is in **Format ▸ Figure**
on hosted plot pages (Distributions included) and retained Study/Report editors. The font
box of **Text style…** and the element panels add **Figure font** to inherit the figure; the
panel-label font of the figure composer uses the same named families.

- In **Format ▸ Figure**, **Arial (default)** saves no font name, so a project keeps saying
  "default". A figure with no font chosen is drawn in Arial: its title, axis labels, tick numbers,
  legend entries and fit label, in Distributions, Voltage dependence, I-V, Noise spectrum, Event
  waveforms, Distribution summaries and Subpopulations. Voltage dependence's caption, the colour
  bars' labels and numbers (Event waveforms, the Noise spectrogram) and the numbers that mark the
  levels of Noise's All-points histogram follow the same font.
- **Other font…** opens a list of every font installed on this computer, with a **Filter fonts**
  box (Up and Down move through the matches). Fonts the system keeps private, such as names that
  begin with a dot, are left out, and so are the faces of symbols (Symbol, Webdings, Wingdings,
  Wingdings 2 and 3, Zapf Dingbats, Apple Symbols), which no figure's text is set in; a project that
  names one still shows it, on its own extra row. The line under the list shows *Aa τ μ Δ Å 0123* in the
  highlighted font. **OK**, a double-click or Return picks it; **Cancel** leaves the font as it
  was. Picking Arial there is the same as the first row, **Arial (default)**.
- A font outside the list — one you picked in **Other font…**, or one a saved project names (from
  an older project, or from another computer) — is shown as one extra row under Courier New, under
  its own name, and the project keeps it until you pick another font. There is never more than
  one such row. The row of a font this computer has stays in the list after you pick a listed
  font, so you can pick it again, until another font outside the list takes its place. If this
  computer lacks the font, the row reads *name — not on this computer* and goes as soon as another
  font is chosen.
- A font this computer does not have is drawn in the first of its substitutes that it does have,
  and its row says so: on Windows, which has no Helvetica, the row reads *Helvetica (drawn in Arial
  on this computer)*; on a Linux computer with only the Liberation fonts, *Arial (default; drawn in
  Liberation Sans on this computer)*. The row still stores the family, so a figure styled on a Mac
  opens unchanged. Arial: Helvetica, Liberation Sans, Arimo, TeX Gyre Heros, Nimbus Sans. Helvetica:
  Arial, TeX Gyre Heros, Nimbus Sans, Liberation Sans, Arimo. Times New Roman: Times, Liberation
  Serif, Tinos, TeX Gyre Termes, Nimbus Roman. Courier New: Courier, Liberation Mono, Cousine,
  Nimbus Mono PS. Any other missing font falls back to Arial, then to Arial's substitutes. If none
  of them is installed, the figure's text is drawn in the font Qt picks for that kind of face: a
  sans-serif font (a serif one for Times New Roman, a fixed-width one for Courier New), the same one
  for the labels and for the tick numbers.
- **Greek letters and symbols** are ordinary Unicode characters. Type τ, µ or Δ into a title or a
  label and it is drawn in the figure's font. A character that font lacks (the subscript zero in
  Times New Roman is one) is drawn in another font installed on this computer: an axis label, a
  legend entry and the titles of the other plot windows try the substitutes above first and then
  the font the system chooses for that character, and Distributions' title leaves the whole choice
  to the system. The PDF export of a plot embeds that font as well. The short list has no symbol
  font.
- **Text style…** (right-click a title, an axis label, a legend entry, the fit label or the tick
  numbers) has the same list beside **Custom font**. Only while **Custom font** is ticked does
  that text use the font picked there; unticked, it follows the figure's font. In this box the
  first row is plain **Arial**: with Custom font ticked and Arial left in the list, that text is
  Arial whatever the figure's font is. Choosing **Other font…** hides the Text style box while the
  list is open and shows it again afterwards.
- A font chosen in **Format** or in **Text style…** is one Undo step of the page's
  history.
- Saved projects keep the same fields: a project that names a font keeps it, and one that names
  none is drawn in Arial.
- **Exports follow the figure.** The PNG and the PDF of a live plot draw what is on screen, and the
  PDF embeds the TrueType fonts it draws with. An SVG keeps its text as text and names the font
  first, then its stand-ins (**Export current figure…**, §12). Comparison figures and the study
  figure editor are drawn by matplotlib. They retain literal text in SVG with fallback families
  and font-backed text in PDF, including supported bold/italic faces. Older frozen captures
  retain their original bytes and may contain outlines. Inspect the actual export on the target
  computer; a fallback font can differ from the requested family. The
  report figures of **File ▸ Export ▸ Generate Report figures…** are Arial too, their PDFs embed TrueType
  (Type 42) fonts, and Greek they write as math text is set in DejaVu Sans (§12).

### Snapshots and compositions in Figures

Use **Analysis Explorer ▸ Export ▾ ▸ Snapshot to Figures…** to name and freeze the current figure.
The saved entry is selected under **Figures ▸ Snapshots** and appears in the same Explorer canvas.
The shared list is the inventory; there is no second Library list to manage. **Analysis ▸ Figure
Library…** and **Snapshot details…** remain routes to the same saved-figure view. Event gallery
still curates individual events and is a different tool. **Save Project** retains the saved entry's:

- PNG/vector SVG picture and exact plotted numerical tables.
- Source identities, analysis settings, appearance and provenance.
- Associated fitted/derived resources and the applied figure specification when available.

Selecting a saved row does not rerun analysis even if its recording is missing. The header describes
that entry's sources and lineage; expand **Analysis settings and provenance** for the captured recipe.
**Duplicate** makes and selects another frozen entry. **Rename** changes only its list name.
**Delete** removes selected entries, leaving unselected snapshots and compositions intact; it asks
first, and **Edit ▸ Undo** puts a deleted saved entry back whole (§9b).

With frozen artwork selected, live **Update**, **Undo/Redo** and **Style** are disabled. The common
**Export ▾** offers **Figure…** with publication sizing/preview, **Data…** for the saved CSV and
**Bundle…** for all retained resources. To edit the artwork, choose a live figure, configure and
Update as needed, edit Format, and capture a new Snapshot.

Saved-entry status describes lineage, not scientific validity:

- **Current:** tracked source/calibration/result lineage matches; the picture still uses its saved settings.
- **Outdated:** source, curation, parameters or calibration changed, or the result was stale at capture.
- **Saved snapshot:** source lineage is unavailable or was not verified at capture.

Opening a saved entry and project changes refresh these checks without detection, baseline estimation
or fitting. Appearance edits do not make scientific source lineage outdated. Pending controls are
recorded separately from the visible committed result. A live figure with no committed result remains
**No data** after reopening, rather than being labelled a saved result merely because it was persisted.

### Multi-panel composition

First save the individual plots as Snapshots. Multi-select at least two saved rows in **Figures**,
then choose **Compose…**. In the composition dialog, check 2–12 figures and edit their panel labels (up to 32 characters),
and use **Move up / Move down** to arrange them in reading order. Choose 1–4 columns. The **Rows**
and **Cols** cells set each panel's span (1–4 cells); a column span must fit the grid. Panels are
automatically packed without overlap and fitted without cropping. Use a wider span for a trace above
smaller summary panels. **Panel spacing** and the label font, size, boldness and color are editable;
sizes are native canvas pixels and scale with publication export. Spacing is in whole pixels. The
label font is the figure-font list (**Figure fonts**, §10) and starts at **Arial (default)**; the
composition stores the family by name, and revising a composition shows the font it was saved with
(one that an earlier Mac build saved in the application font, a private face, shows it on a row of
its own, **Application font (older figure)**, and keeps it so the letters match the saved panels;
its SVG writes Arial for those letters, and choosing Arial changes them everywhere). The label
colour button shows the colour itself. The Arial labels match the panels of figures saved by this
version with no font chosen, which are Arial. A figure saved to the Library by an earlier version is
a frozen picture: its text stays in the font it was drawn in (the application font when none was
chosen), so Arial labels will not match its panels (on a Mac, where the application font is a
private face, the list has no row for it; where it is an ordinary family such as Segoe UI, **Other
font…** lists it, so it can be picked to match). To get Arial panels, reopen the Analysis tool,
generate the figure again and use **Snapshot to Figures…**. Panels with a fit label, a caption or
per-element text styles are composed as frozen pictures when axes are shared. **Update preview**
builds a frozen composition; changing the selection, labels or layout invalidates that preview until
you update it again. **Save to Figure Library** selects the new entry under **Figures ▸ Compositions**
and does not modify any component figure. Save the project to retain it.

**Share X range / Share Y range** uses the union of the saved view ranges on detached copies of
compatible Cartesian plots. It does not stretch an independently scaled picture and call that a
shared axis, and it does not change live zoom ranges, observations or fitted parameters. Matching
axis labels, units, scale, linear/log mode, direction and tick formatting are required. NanoScope's
built-in readable axes retain their exact notation and unit conversion, including linear and
logarithmic dwell axes displayed in milliseconds and the PSD's power-of-ten labels. Some plots
cannot be replayed faithfully with new ranges—such as heatmaps, unknown/custom axis formatters or ticks, error bars,
annotations, per-point palettes or customized legends. Those figures still compose with their
original independent axes. Compatible simple I–V, Population Scatter and PSD plots can share
ranges. Uniform point styling is retained; differing point styles are not flattened. A panel
re-drawn with shared axes keeps the font of the figure it was saved from in its title, legend rows,
axis labels and tick numbers. (A model saved by an earlier version has no font for its legend rows,
which are then drawn in the application font; save the figure again.)
Older snapshots without a Cartesian model also use independent axes. A shared-axis refusal is a
reason to keep independent axes, not to remove scientific annotations needed to interpret a plot.
Save a new Figure Library snapshot to capture the extended unit-aware model. Older NanoScope
versions refuse to replay this newer model, while retaining its frozen picture and independent-axis composition.

New snapshots can preserve supported standard legends when sharing ranges. **One shared legend**
requires every panel to have the same ordered labels and matching symbol/line styles in a faithfully
replayable Cartesian model. It renders that legend once and removes the matching duplicates from
detached panel copies. Different names, counts, colors or custom legend items are refused, not
silently merged. Keep independent legends in those cases. Older snapshots remain usable as frozen
panels; saving a new source snapshot captures the extended legend model.

Select the composition in Figures, then use **Export ▾ ▸ Figure…** (PNG, SVG, PDF, mm/inches
and DPI). A composition's bundle stores a panel index at the top level; each panel's **original,
exact** numerical tables, configuration, provenance and rendering resources remain under its
`panels/panel_NNN/` folder. No concatenation or rescaling changes the original numbers. Compositions
are labeled **Saved snapshot** rather than claiming that all component analyses were refreshed.

To revise an existing composition, select it under **Figures ▸ Compositions** and choose
**Revise composition…** in the saved-figure view.
The composer restores its panel order, labels, column count, spans, spacing, label styling and
shared-range/legend choices. Older layouts retain their equal-grid defaults. Reorder or
uncheck panels, edit labels, change the layout and select **Update preview**. A revision can retain
1–12 panels. **Save as new figure** creates a separate Composition entry; the selected composition and
all original panels remain unchanged. Changing layout after preview disables saving until a new
preview is generated. Cancel saves nothing.

Revision uses the **embedded original snapshots**, not today's similarly named figures or live
analyses. It therefore works even if separate source figures and recordings are unavailable.
Nested compositions stay intact as single panels; they are not automatically flattened. Changing
shared-range choices starts again from the original saved ranges, avoiding repeated rescaling.
Revision lineage is retained in the project and portable figure bundle. Save Project to keep both
versions. A project switch during editing cancels the save, even if the incoming project contains
identical figures; ordinary background checkpoints do not cancel it. Unsupported composition
versions or damaged panel resources block revision without replacing the stored figure.

### Lasso selection in Scatter and PCA

In the **Distributions** page, generate a Scatter or PCA plot, then enable **Lasso select** on the
status line. Histograms, KDE contours and the Event-count heatmap have no points to select, so Lasso
select is unavailable there. Drag an outline inside the plotting area and release to select the
enclosed displayed events. Selection uses event identifiers, not point positions or table row numbers; it follows the
displayed logarithmic coordinates when applicable. Ctrl/Cmd/Shift toggles the enclosed events in
the selection. A plain outline around no points clears the current plot selection.

The detector event table shows one source at a time. If the outline contains points from several
sources, a dialog lists their names and counts so you can choose one; Cancel leaves selection
unchanged. Manual-measurement points can be highlighted but are not detector event-table rows.
Esc or right-click cancels the gesture and returns to pan/zoom. A redraw or canvas change cancels
an unfinished outline. The temporary outline is not included in figure exports. Selecting events
does **not** accept/reject them, change their masks, remeasure amplitudes or run an analysis.

### Optional distribution summaries

Open **Analysis ▸ Distribution summaries…** to compare existing measurements without changing
the established histogram, fitting or detection workflows. This page is opt-in: opening it, changing
its controls or returning to its tab does not calculate a new result.

You can also find it through **Analysis home → Distribution summaries → Open Distribution
summaries**. It is not the Histogram option inside Distributions. Use **Data & analysis ▸ Sources**
and **Plot** for the controls below. **Update plot** and
**Update plot ▾ ▸ Refresh from recordings** both calculate a new summary from current inputs; the latter is
not simply refreshing the list. Unapplied controls leave the previous figure visible.

1. In **Data & analysis ▸ Sources**, check the desired sources. Each stays a separate distribution; values are not pooled.
   **Accepted events only** is on by default. Choose dwell time, median depth, fractional depth or
   the explicitly selected amplitude. Values keep their recorded units and measurement domain.
2. In **Plot**, choose the measurement and summary and press **Update plot**:
   - **ECDF:** the unweighted fraction of finite observations less than or equal to each value,
     `F(x) = count(X ≤ x) / n`. Repeated values share one right-continuous jump.
   - **Empirical survival (uncensored):** `P(X > x) = count(X > x) / n`. This is **not Kaplan–Meier**:
     it makes no censoring, detection-efficiency or missed-event correction and must not be
     interpreted as a censoring-corrected lifetime analysis.
   - **Box:** Q1, median and Q3 use linear-interpolated quantiles. Whiskers reach the outermost
     observations inside the 1.5-IQR fences; circles retain observations outside those fences.
   - **Violin:** Gaussian KDE with Scott bandwidth. The grid control changes where density is
     evaluated, not the bandwidth rule. The shape is drawn only across the observed range;
     omitted tails are not renormalized. Each source has the same peak display width, regardless
     of its event count. For fewer than three observations or constant data, observed values are
     shown without inventing a violin. Large inputs are refused rather than silently subsampled.
3. Read the counts and **Full details**. Non-finite or nonnumeric measurements are excluded and
   counted, not imputed. Missing acceptance flags, sparse data, differing calibration/baseline/
   normalization and incompatible selected-amplitude choices are disclosed. In particular, the
   stored `depth_pA` column can describe a normalized signal rather than literal picoamps.
   Boolean, complex and typed date/time measurements are refused, as are integer measurements
   beyond ±2⁵³; they are not silently converted or rounded. Long display names are abbreviated
   in plot labels, with complete names retained in details and exported numerical provenance.
4. Use **Format** to style the committed graphics without recomputing the summary or resetting
   zoom. Data/Analysis edits leave the previous result visible and marked as unapplied until Generate.
   Edit a legend entry on the canvas or in Format for a short figure-local condition label, and
   choose its **Format ▸ Series** row for local colour. These edits use the figure's Undo history.
   **Project Sources…** saves defaults for that exact recording/segment, channel and detector for
   new or explicitly refreshed figures. Save the project to persist defaults; frozen figures
   remain unchanged. Original identities remain in tables and Details.
   ECDF and survival ticks retain probabilities between 0 and 1, without automatic SI scaling.
   Measurement ticks stay in the recorded units stated on the axis. **Generate** puts the typed
   Title, X label and Y label back to automatic when it commits another measurement or summary (one
   Undo step; the status line at the bottom of the window names them for ten seconds). A new
   measurement also takes the range pinned on the value axis, in both pairs; a new summary takes
   no range. Generating the same pair again, with another source ticked or after the project is
   reopened, keeps them.
5. Export the committed picture or plotted-coordinate CSV. Save to the Figure Library to retain
   source observations, summary values, draw coordinates, method settings and provenance together.
   Project reopening paints the stored coordinates; it does not rerun ECDF, quantiles or KDE.

These are descriptive summaries of the observations that were actually recorded and selected.
They do not change baseline removal, event detection, amplitude estimation, existing fit defaults,
calibration or previous numerical exports.

Method references: [SciPy ECDF / empirical survival](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ecdf.html),
[NumPy linear quantiles](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html),
[SciPy Gaussian KDE / Scott bandwidth](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html),
and [Matplotlib's 1.5-IQR box-plot convention](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.boxplot.html).

---

### Comparison figures: facets, pair matrices and individual events

Open **Analysis ▸ Comparison figures…**. This opt-in page displays measurements already stored
in event tables; opening it never detects events, recalibrates currents or fits a model.

The equivalent catalog route is **Analysis home → Comparison figures → Open Comparison figures**.
The **Figure** choice and its detailed controls are under **Data & analysis ▸ Plot**. Opening or returning to this page does not generate new comparison
geometry. Press **Generate** deliberately; **Update plot ▾ ▸ Refresh from recordings** in the Explorer executes the same
generation path. Checkmarked sources are included; simply highlighting a row does not include it.

1. In **Data & analysis ▸ Sources**, check the recordings to compare. In **Plot**, choose the figure type. **Accepted events
   only** starts enabled. Sources remain separately identified, even when their names or event
   IDs repeat. Missing sources can still be viewed in a saved snapshot but cannot be regenerated.
2. In **Plot**, configure the selected view, then press **Update plot**:
   - **Faceted comparisons:** choose X and Y measurements and the number of columns. One scatter
     panel is drawn per source with shared numerical axis limits. Optional logarithmic axes
     exclude nonpositive values explicitly; they do not transform the stored measurements.
   - **Pair-plot matrix:** select two to five features in the checklist: click a row to tick it.
     The line under it counts your choice (*4 of 8 selected · pick 2–5*); once five are ticked the
     others are greyed until you untick one, and **Default features** returns to dwell, depth,
     event area and SNR. A generated figure opens fitted to the canvas, and stays fitted when the
     controls above change size, until you zoom or pan it. Off-diagonal panels show individual-event
     scatter plots; diagonal panels show separate-source count histograms with common bin edges.
     There is no KDE, regression, correlation estimate or automatic confidence interval. Missing
     values are handled separately for each panel, so one missing feature does not remove an
     event from every other comparison. Axes retain their individual feature labels and units.
   - **Individual-event overlays:** choose a measurement and **Strip** or **Swarm**. Strip uses
     deterministic horizontal spreading. Swarm computes a collision-avoiding layout once on
     Generate. Horizontal position is a display aid, not another measurement. Optional boxes
     use linear quartiles and 1.5-IQR sample whiskers. All retained observations are drawn,
     including outliers. Increasing marker size later can create overlap without moving events.
3. Read **Details — methods and provenance** for selected and excluded counts, calibration and
   measurement-domain warnings, method settings and complete source names. Warnings are not
   printed on the figure. The `depth_pA` field is the original median depth; **Selected amplitude**
   is the separate, explicitly curated amplitude. Neither is recalculated by this page.
4. Use **Format** for typography, background, grid, marker size and line width. Source colours
   retain recording identity. Styling uses saved geometry; it never recalculates bin counts, box
   statistics or swarm offsets. Data/Analysis changes remain drafts until Generate. **Fit canvas**,
   scrolling and dragging magnify/pan the canvas only; exports retain the complete figure.
   Format legend/series controls offer local labels and colours; **Project Sources…** sets explicit
   project defaults. Short labels appear on facets and legends; full identities and overrides
   remain in Details and the saved configuration. Duplicate names are disambiguated,
   not treated as one source. Saved geometry and numerical exports do not change.
5. Use **Export current figure…** for PNG, PDF or SVG and the shared physical-size/preview controls.
   The figure's text is drawn in the font chosen in **Format ▸ Figure**, followed by that font's installed
   stand-ins, matplotlib's own sans-serif, serif or monospace face and DejaVu Sans (in Arial when none
   is chosen); a character the font lacks, such as a subscript digit in Arial, is drawn from the next
   of them that has it (on a line that holds a typed sub- or superscript, from DejaVu Sans). Current
   SVG export retains literal text with fallback font families; PDF retains font-backed text. Older
   frozen snapshots retain their original outline content.
   **Export plotted values CSV…** writes committed drawing values with primitive type, source and
   measurement labels. Use **Snapshot to Figures…** or **Save figure bundle…** to retain source
   observations, panel exclusions, exact geometry, configuration and full provenance together.
   Project reopening draws the saved snapshot without requiring the original recordings.

Limits are explicit: at most eight sources and 50,000 selected rows; pair matrices allow 10,000
selected rows and 250,000 plotted observations. Swarm allows at most 500 rows per source and
2,000 overall and may refuse a crowded layout. Use Strip for larger sets. Nothing is silently
subsampled. Figures can be used as frozen panels in compositions; detached shared-axis editing
is not offered for these already-multi-panel canvases. These comparisons do not change baseline
removal, detection, calibration, amplitude estimation, fitting defaults or existing numerical exports.

In Comparison figures, **Update plot** puts the typed Title, X label and Y label back to automatic when
it commits another figure type, another X, Y or measurement, or other pair-matrix features (one Undo
step; the status line at the top of the page begins with the sentence until a later change rewrites
it, or until a title or label is typed again, as by the **Undo** of the reset); generating the same
figure again keeps them. Format exposes supported axis properties; a changed quantity clears
the affected saved axis range and major-tick override in the same history step.

### Event waveforms: alignment, band and events

The **Ensemble** tab of **Event waveforms** resamples each accepted event onto **Points**
samples and overlays them, with the mean (solid) and median (dashed) on top.

The colour-bar label (*Event count*) and the marginal *count* labels can be edited in the figure;
they are saved with the appearance.

- **Align** applies when **Normalize time** is off. **start** and **center** put each event's
  first sample or midpoint at t = 0. **extremum** puts each event's deepest sample at t = 0: the
  sample inside the event where polarity × (current − baseline) is largest, the sign the event
  table measures depth with. A blockade that lowers the current and one that raises it (a
  negative open-pore current, or an enhancement) are both aligned on their deepest point. The
  polarity is the detection's; a table that recorded none has it measured from the trace, and
  **Full details** says which. The extremum can be anywhere in an event, so the window reaches the
  longest dwell plus **Pad %** to both sides of it, and every drawn event lies wholly inside. As
  with start and center, an event whose window runs off the trace is skipped and counted in the
  title. An event with no finite sample inside its own span has no deepest sample; it is skipped
  too, and counted separately as *with no finite sample* (the CSV's `no_finite_sample_count`).
- **Band** shades the spread of the events: **Mean ± 1 SD** (the sample standard deviation)
  around the mean, or **Median IQR (25–75 %)** around the median. The default is **None**. The
  band is worked out from the traces already drawn, so choosing one does not re-read the
  recording and keeps your zoom. It uses the same events as the mean and median at every point.
  Where any event's window holds a non-finite sample (a gap in the trace), the mean and median are
  not defined, and the band is left out there with them; **Full details** says at how many points.
  With fewer than 2 events no band is drawn. **Export data (CSV)…** adds `band_lower`,
  `band_upper`, `band_kind` and `n_events_at_point` to every row; `n_events_at_point` is the
  number of events behind that row's mean and median, 0 where they are not defined.
- **Events** limits the ensemble to one of the Event gallery's subsets of the accepted events:
  **Unreviewed**, **Unlabelled**, a **Labelled:** label, or **Hand-made only** / **Detected only**
  when the table holds hand-made events. The default, **All accepted**, is the old behaviour.
  Rejected events are never drawn. The Event-count heatmap always uses every accepted event.
  Subpopulation subsets are not offered here yet. The title and the CSV's `ensemble_subset` column
  name the subset.

The alignment, band, subset and the band's numbers are saved with the project's figure snapshot.
A reopened ensemble draws the saved band without recomputing it.

Changing the heatmap's **X** or **Y**, switching between the Event-count heatmap and Ensemble tabs,
toggling **Normalize time**, or changing **Align** (once time is a duration in ms, when it is what t = 0
means on the ensemble's X axis) puts the typed Title, X label and Y label (shared by both views)
back to automatic as one Undo step, and the status line at the bottom of the window names them for
ten seconds. A range pinned in Axis properties on an axis that moved goes in the same step: the
heatmap's **X** takes the map's X range and its **Y** the map's Y range, **Normalize time** takes
the ensemble's X range, and switching tabs takes none (each view keeps its own). **Align** takes the
ensemble's X range too. **Log x** and **Log y** take the range of their own axis of the map in the
same way, with a sentence (*X range reset: the plot now shows median depth against log10 of dwell.*)
and without the words, because the map draws log10 values on a linear axis while one is ticked.
Changing **Log scale** in the map's Axis properties takes no range: that dialog commits the range
typed beside it, and unticking Log scale there to type a range in milliseconds is how the map's X axis,
which opens on a log axis, is pinned. A range left as the dialog opened with it is carried across to
the new units instead (log10 of it, or ten to the power). Bins, the colormap, the band, the subset
and the number of points keep both the words and the ranges.

---

## 11. Noise spectra (PSD)

With one curve, the fitted 1/f exponent α (and the bins and band it rests on) is shown in the fit
label on the PSD view; with an overlay it stays in the legend row.

**Analysis ▸ Noise spectrum…** opens the **Noise spectrum** page of the Analysis Explorer: the
log-log current-noise spectrum every
nanopore paper uses to grade a pore. By default it runs on the **raw calibrated trace** (no
detection needed, no filter chain applied; **Signal** can choose the processed trace instead, see
*Raw or processed signal* below), over a chosen quiet open-pore segment, and separates the three noise
regimes: the low-frequency **1/f (flicker)** power law (α and the 1 Hz magnitude are fit and the
line overlaid), a **mid-log-frequency median proxy** (a heuristic summary band, not proof
of a white-noise plateau), and the high-frequency **dielectric /
capacitive rise**. It reports the **band-integrated RMS noise** — a total, the standard
`<1 kHz / 1-10 kHz / 10 kHz-Nyquist` split, and a live read-out over a band you set.

**The window never invents a unit.** A current channel whose file declares none — the default state
of every fresh HDF5 and CSV — is reported as `(units unknown)` on every read-out and in the legend,
the y axis reads *PSD (units unknown — set them in Calibration)*, and the summary carries a note
saying every magnitude above it is a bare number in the file's own scale, not a current in any named
unit. Set the channel's units (and gain) in **Calibration** to make the noise figures physical. In
builds before this one the blank was filled in with `pA`, which printed a 4.2 fA noise floor for a
recording whose own loader note said the magnitudes suggest nA.

**Setting the window:** *Start* and *End* display milliseconds from the start of the
recording and retain seconds internally, while the trace's x-axis is the instrument clock in ms (§2), so a recording with a non-zero
t₀ will not agree with what you read off the trace. Bracket the quiet stretch with the Measure
tool's cursors and use **Analysis ▸ Noise spectrum of the measured region** instead — the selection
is carried as sample indices, so the two clocks cannot be confused.

Switching **Show** to another view, or **Amplitude spectral density** on or off, puts the typed
Title, X label, Y label and the 1/f fit label's wording (shared by all four views) back to
automatic as one Undo step, and the status line at the bottom of the window names them for ten
seconds. A range pinned in Axis properties belongs to one view, so switching **Show** takes none
(Spectrogram and back keeps the PSD's); **Amplitude spectral density** changes what the PSD's Y
axis shows, so it takes the PSD's Y range in the same step and leaves its frequency range. The
log-log toggle, the Welch settings and the choice of recording keep them.

### Raw or processed signal

**Signal**, in the **Recording** group, chooses the trace the page analyses:

- **Raw (calibrated)**, the default: the calibrated trace, with no filter chain. Its curves,
  numbers, exports and saved project content are the same as before this choice existed.
- **Processed (Preprocess chain)**: the trace after the Detect tab's Preprocess chain (§5)
  as it is set now, low-pass included. It is the chain detection and **Export processed trace**
  use, applied the way they apply it: over the whole recording, with the *Start*/*End* window cut
  out afterwards, so the window holds no filter start-up.
  **Normalize** is the one stage this page leaves out (below). One chain, the form as it stands
  when you update, is applied to the primary and to every **Compare with** recording.

The control's tooltip says the same: *Raw: the calibrated trace.* and *Processed: the trace after
the Detect tab's Preprocess chain as it is set now, applied to every compared recording.
Normalize is left out.*

The choice is a compute setting. Changing it makes the page pending (the **Update plot** tooltip
says *signal basis*) and it takes effect on **Update plot**, for all four views: PSD/ASD, FFT
magnitude, spectrogram and all-points histogram. The chain runs when Update plot is pressed, once
per recording, and each recording's processed trace is kept with the result: an Update that
changes only the view, the display, the time span or the Welch settings does not run the chain
again. On a recording of 2 million samples or more the page's status line reads *Applying the
Preprocess chain to A.dat…* while it runs (with a wait cursor on Windows and Linux); the page does not
respond until the chain has finished, and it cannot be cancelled. A low-pass alone is quick; with
baseline drift enabled a long recording can take several seconds or more.

**A recording over 30 million samples is not processed.** The chain runs over the whole
recording and needs several times the trace's size in working memory, so above the limit
Processed is refused for that recording before the chain is tried: *A.dat: Processed needs the
Preprocess chain run over the whole recording, and this one is too long for the Noise page (45 M
samples; the limit is 30 M). Use the Preprocess workspace's Spectrum preview on a window
instead.* The limit counts the whole recording, not the *Start*/*End* window, and applies only
while at least one stage is enabled.

**A processed result names its basis.** The title of every view ends by naming the chain, for
example *PSD — A.dat (processed: Low-pass Bessel 8 · 2 kHz)*; a chain longer than 48 characters
is counted instead (*(processed: 3 stages)*). The ending is kept behind a title you typed: *Pore
7* is drawn, and exported, as *Pore 7 (processed: Low-pass Bessel 8 · 2 kHz)*. A title you hid
stays hidden, and the PSD view's picture then carries no marker. **Noise details** opens with
*Signal: processed — Low-pass Bessel 8 · 2 kHz* and *The Detect tab's Preprocess chain,
applied to every curve.* The FFT, spectrogram and histogram captions carry the same *Signal:
processed — …* line. **Export data (CSV)…** adds the columns `signal_basis`, `signal_chain` and
`signal_chain_params`; the last holds the chain's parameters as they were used (Normalize
excluded) as compact JSON, so an exported spectrum can be tied to an exact chain. A raw result
adds none of these.

**Normalize is left out.** Normalize only rescales and re-centres the trace, so it does not
change the shape of a spectrum, and the page's axes and read-outs are in the channel's units.
With Normalize on in the form, Processed is built without that stage. The chain text then ends
*· Normalize left out* (*Low-pass Bessel 8 · 2 kHz · Normalize left out*, or *(processed: 3
stages · Normalize left out)* when counted), and **Noise details** adds the note *Normalize is
left out here, so the spectrum stays in pA.* The note names the unit every curve declares;
otherwise it says *the channel's units* or, for several curves, *each channel's own units*.

**A later chain edit marks the figure; nothing recomputes.** Change the chain after a processed
result (which stages are on, or an enabled stage's values) and the figure is marked **Stale**,
with *Preprocess chain changed* in the **Update plot** tooltip, until you update or put the chain
back. Selecting another event table can do this too, because each table has its own form. The
Normalize settings are no part of this: editing them marks nothing. The mark is a judgement, not
an edit, so it does not count as an unsaved change to the project. A raw result is not affected.

**Processed never falls back to raw silently.**

- With no stage enabled, Processed is the raw trace: the title ends *(processed: no stage
  enabled)* and the details note *No Preprocess stage is enabled, so Processed is the same as
  Raw. Measure and Export may still use the stored detection's chain.* This page reads only the
  form.
- A recording whose processed trace cannot be built gets a sentence that names it: the size
  limit above; *this recording is too short for the Preprocess chain's filters.*; *not enough
  memory to run the Preprocess chain over this recording.*; or, for any other failure, *the
  Preprocess chain could not be applied:* and the reason.
- Where that sentence appears depends on what the figure shows. When it already shows a result
  and the primary recording is refused, **Update plot** changes nothing (the curves, the
  details, the title and your pending choices stay) and the sentence is on the page's status
  line. When nothing is drawn yet, the sentence is the page's message. A **Compare with**
  recording that is refused is left out, with the sentence in a NOTE line. In a standalone legacy
  Noise window, which has no Update plot button, a refused primary is always the window's message.
- Baseline advisories the chain raises for a recording, such as a detrend that amplified the
  wander it should remove, are added to that recording's NOTE in **Noise details** and to the
  FFT, spectrogram and histogram captions, each cut to its first sentence.

**Saved with the figure.** The choice and the basis of the saved spectrum are kept in the
project, in a **Duplicate** and in a **Snapshot**; the figure's Undo and Redo step its look and
leave the choice alone. A Noise template or recipe keeps the choice when it is Processed. One
without it (every template saved before this choice existed, and any saved on Raw) leaves the
page's choice as it is, like any other setting a template does not carry. A figure saved without
it is Raw. The project format is unchanged (v13). A v13 build from before this choice opens such
a project and shows the saved spectrum, but without the *processed* label; if it recomputes, it
does so from the raw trace.

**After reopening, only the view that was on screen comes from the file.** A reopened project, a
**Duplicate** and an inactive figure whose editor was unloaded all show the saved spectrum and
the view that was on screen when it was saved, without computing anything. The other views are
not taken from the file: the next **Update plot** that shows one computes it again, so a view
never shows a result made under another Signal choice, chain or time span. This holds for raw
figures too.

The ML detector's preprocessing (**ML preprocessing…**, §5) is separate and is not offered here.

### Comparing two pores

Pick the **primary** recording in *Source*, then tick any other open recordings (segments included)
in **Compare with**. Their spectra are overlaid on the same axes, each in its own colour with a
**legend** giving its name and total RMS. Every curve uses the same Welch settings and the same
**Signal** choice, so the comparison is like-for-like, and every curve is **reported separately**: its own noise summary
(α, mid-log median proxy, band RMS), its own sample rate and Nyquist, its own units, and its own band-RMS
read-out. A comparison recording shorter than the chosen window is analysed over what it has, and
says so.

> The **shapes** of two spectra are always comparable (α, where the floor sits, where the capacitive
> rise starts). Their absolute **heights** are not, until the recordings share a real current
> calibration — a PSD value is a squared current, so it carries the amplifier gain. The window
> prints that caution, and calls out curves that are in different units.

### Spectrogram colour limits and frequency axis

The spectrogram's colour runs over log₁₀ PSD. **Spectrogram colour limits**, under Style beside the
colormap, is **Auto** by default: the 2nd to 99.8th percentile of the spectrogram's cells, so one
bright line cannot wash out the rest. **Manual** takes the **Low** and **High** you type, in the
colour bar's unit (−6 means 10⁻⁶ in the PSD's squared units per Hz), so two spectrograms can be
put on one scale. Switching to Manual starts from the limits on screen. **High** always stays
above **Low**: each box stops one step short of the other. Cells outside the limits take the end
colours. The caption gives the limits in force and their linear values in either mode; Auto
percentiles are always taken on the original frequency grid.

**Log frequency (display resampling)**, in the Spectrogram's view options, draws frequency on a
log axis. The spectrogram's bins are evenly spaced in frequency, and an image can only stretch an
even grid. So the bins are averaged, weighted by overlap and in linear power, onto 512 log-spaced
display rows. A row inside one bin repeats that bin, so the lowest bins show as blocks of their true
width. The 0 Hz bin has no place on a log axis and is not drawn. The caption says all this, and
the axis is labelled *display resampled*. **Export data (CSV)…** keeps the original
linear-frequency grid on either axis; its metadata row records the axis and the display rows. Auto
colour limits come from the original grid, so switching the axis does not change the colour scale.

Neither control recomputes the spectrogram or resets your zoom. Switching the axis keeps the time
range. A frequency range you narrowed is carried into the new axis; a view that shows the whole
spectrogram is fitted again, so switching there and back returns to the same view. Zoom back and
Zoom forward start again after a switch, because the views they held were on the other axis.
Both are saved with the project.

### Spectrogram timing and large selections

The spectrogram caption distinguishes four quantities that are easy to confuse: the FFT source-block
duration, overlap hop, drawn column step, and nominal temporal support after display columns are
merged. When a long spectrogram must be narrowed to the screen, NanoScope uses equal-width fractional
column averaging: every complete source column contributes, the mean is preserved, and a short leftover
group cannot make the final column appear to have a different duration. Standard Welch segmentation can
leave fewer than one hop of trailing requested samples outside a complete block; the caption states that
tail explicitly. **Export data (CSV)…** records each
drawn bin's start/stop time, contributing source-column count, block duration, hop, drawn step and
nominal support, plus the analysed and uncovered-tail sample counts, so the image can be reconstructed
without guessing its time geometry.

Very large FFTs and spectrogram matrices are refused *before* their full float64/SciPy work arrays are
allocated. The message gives the requested size and asks you to analyse a shorter **Segment** or the
**Visible view**. This is a resource guard, not silent downsampling of scientific output.

---

## 11a. Reopening a project

A project stores **references**, not signal: each recording's path plus the sample range you
loaded, and everything you cannot cheaply recreate (calibrations, with the unit each channel had
under its earlier gains, the acquisition-bandwidth and
sample-rate / time-unit declarations made on the Recording tab, layer view state and stable recording
colours, curated event tables, the form settings you changed for a table and have not run yet,
manual measurements, segments). Reopening it reopens those files from disk. Undo
history is not part of it (§9b), and neither is the ML detector's probability (the **ML
confidence track**, §4): an ML table reopens with its events, and the probability comes back with
a re-run.

**If a source file has changed, the app says so.** A path is a *name*, not a recording — re-exporting
from Clampex over the same filename leaves the name identical and the data completely different. The
project records what each file contained when you saved it (its sample count, its size and a content
digest), and on reopen a mismatch raises a banner naming what differs and **how many of the restored
events now lie past the end of the recording**. The project still opens; nothing is thrown away.
Re-detect on the new file, or point the project at the original.

**A project finds its recordings beside itself.** The paths a project stores are the ones on the
computer that saved it, so they lead nowhere once the project is sent to a colleague or its folder is
moved. Keep the project and its recordings in one folder and that no longer matters: a recording
missing from its stored path is looked for next to the project file, and in a subfolder with the name
it had before (`data/run1.abf`). A file there is used only when its size and content digest are the
ones the project recorded. The banner names what was found; save the project to record where the
files are now. A file with the right name and other contents is not used, and the banner says why;
nor is any file when the project carries no such record (one saved by an older build), because there
is nothing to check it against. To hand someone a project, send the folder.

**A damaged project file is refused as damaged, with the fix named.** A `.nanoscope` that begins
like a project but is cut off (an interrupted copy or sync) is refused as *"damaged or truncated…
Restore it from a backup, or copy the original again"*; corruption caught mid-read fails the
archive's integrity check with the same advice. Only a file that never was a project is called
*"not a NanoScope project (not a ZIP archive)"*.

**A save never silently overwrites newer work.** If the project file changed on disk since this
window last read or saved it — another NanoScope window, another machine, a sync tool — Save asks
first, with Cancel as the default and *Save Project As…* suggested to keep both. Nothing is
reverted without the question. NanoScope compares the file's contents, not only its timestamp and
size, and keeps the final comparison and replacement inside one cross-process lock. An overwrite
answer approves only the exact revision shown: if a third writer saves while the question is open,
NanoScope asks again. The same protection catches two first-time saves that choose the same new
project name.

**While a project reopens, the window waits for it.** Its recordings are read one after another, and
until the last one is in, NanoScope takes no edits, no saves and no further recordings. The status
bar says which recording it is reading, with **Cancel** beside it; **Help**, **Open Project…**,
**Open Recent Project** and **Quit** stay available. If an error stops the work saved for one
recording from being put back, that recording is left closed, the others still reopen, and the
banner names it with the reason; everything saved for it stays in the project. If the reopening
itself fails, the banner says so: what is on screen may then be only part of the project, **Save**
asks for a new name, and the project file stays as it was.

**If you cancel a restore, it says what it did not load.** Pressing *Cancel* while a project is
reopening stops the recording in flight *and* the ones still queued behind it — so a restore you
cancel is a partial one. The banner names how many recordings were not loaded and does not claim
the project was restored, and the project stays marked unsaved so a later Ctrl+S cannot quietly
write the shortfall back out. Those recordings are kept in the project file, not dropped; reopen it
to load them. A source file that was found but could not be *read* is reported separately, with the
reader's own reason (an unsupported ABF variant, a saved window that no longer fits a re-exported
file, permissions) rather than as a file that could not be found.

The check is deliberately quiet when it has no evidence: a project saved by an older build carries no
such stamp, and a file whose modification time moved but whose contents did not (a copy, a sync
folder) is not a change. A warning you can trust is one you only see when something really happened.

**The app never analyses a recording it is not drawing.** A project can legitimately be saved showing
a deliberate multi-recording overlay, and reopening it reproduces that view exactly. If the restored
detection belongs to a recording the saved view did not include, that recording is **added** to the
view — nothing already on screen is hidden — and the banner says so. This is also why *Detect over
the visible view* refuses, with a reason, on a channel that is not on screen instead of silently
running over the whole recording.

**A run in flight belongs to the recording it started on.** Close a recording while a detection is
running and the answer is discarded and reported, rather than reappearing on the next thing you open
under that name — including a re-opened load of the same file, which is a different recording as far
as your numbers are concerned.

**Saving writes the file you named.** Every file this app writes over your own data — the project,
the calibration sidecar, exported events, exported figures — is written to a temporary file beside it
and moved into place in one step, so an interrupted or failed save leaves the previous version
completely intact rather than a truncated one. Three consequences worth knowing:

- **A symlink is followed.** If `current.nanoscope` is a link into a dated folder, the file it points
  at is the one written and the link still points at it. The save says so the first time — the file
  that changed is not the one you clicked — and then stops repeating itself.
- **Finder tags, colours and comments survive**, as do the file's permissions and owner. A project
  you marked read-only (`chmod 400`) is **refused** with a message instead of being overwritten.
- **A hard link cannot be preserved.** Replacing a file gives it a new identity on disk, so any other
  name for the same file keeps the *previous* contents. The save names those other names when there
  are any; nothing else in the app can tell you this after the fact.

---

## 11b. Recovering unsaved work after a crash

NanoScope keeps a private emergency checkpoint while your analysis is unsaved. It takes one after
about **5 seconds without another edit**; if you keep curating continuously, a **20-second maximum**
prevents each new click from postponing the checkpoint forever. It also takes one at once when you
export events, when a detection or batch run starts, and when you switch to another window or
application. The status bar shows **Recovery copy saved HH:MM** after each one. If a checkpoint
cannot be written, a banner says so and stays until a checkpoint of that work succeeds (NanoScope
retries every 30 seconds); until then, save the project. If another NanoScope window or tool
retired this window's recovery folder, the banner says crash recovery is off for as long as the
window stays open. The checkpoint contains the same
restorable analysis state as a project — calibrations, view state, detector tables, curation,
labels, fits, segments, manual measurements, the analytical workspace of §11c and the copy of your
plot presets and templates. As with a project, recordings are path references; their raw signal
is not duplicated, and the ML detector's probability (§4) is not kept.

After NanoScope or the computer stops unexpectedly, the next launch presents **Recover unsaved
NanoScope work**. It names the work: the project file (or *an unnamed analysis*) and its revision,
when it was last edited, the recordings, each event table with how many of its events are
accepted, how many old hand measurements it holds, and the NanoScope build that wrote it. A
checkpoint that belongs to another NanoScope window that is still open is never offered.
Choose:

- **Recover** — open that checkpoint. The title begins with `•` and Gallery/Inspector say
  **Unsaved changes**. This is intentional: the private checkpoint has not become a durable project.
  Press **Ctrl/⌘+S** and choose a `.nanoscope` file to keep it. If the recovered work came from a
  named project, that path is suggested, but NanoScope does not silently overwrite it.
  Recovering adds any plot preset or template in the checkpoint that this computer does not have,
  as opening a project does (§11c), and the banner names it.
- **Discard** — move both checkpoint generations of only the session named in the question to the
  **Discarded** folder inside the recovery folder, where they are kept for 7 days. If another
  crashed NanoScope window also left work, it is offered separately.
- **Show in Finder** — reveal the private checkpoint folder, then return to the same Recover/Discard
  question. This does not consume or modify the checkpoint.
- **Not now** (or close the question) — leave the checkpoint untouched and continue with an empty
  window. It is offered again on a later launch; a checkpoint holding work is kept for 90 days.

If a checkpoint cannot be read by this build (it was damaged, or a newer NanoScope wrote it), the
launch says so (*N recovery copies could not be read by this build*), with **Show in Finder**. Those
files are kept; open them with the newer build. Discard at the close question (or before **Open
Project…**) after a recovery also moves the checkpoints to Discarded for 7 days. So does **Close and
discard the events** on the last recording, if the analysis was never saved or recovered and no
figure page was opened. If a recording of a recovered or reopened project is missing, or is found
but cannot be read, the banner says its event tables were kept, with their row counts, and that they
will be saved with the project; put the file back at the same path (or, for a project, beside the
project file: §11a) and reopen to see them.

NanoScope retains two complete generations. If the newest file was interrupted or damaged, the app
validates it and offers the preceding good generation instead. A successful project save removes
only checkpoint revisions represented by the project that actually reached disk; an edit made while
that save was finishing remains unsaved and recoverable. A cancelled or failed save removes none.

Treat recovery as a safety net, not as file management or a backup. Its retention is bounded, it
does not include undo/redo history, and the private files are not designed for sharing. Save a named
`.nanoscope` project whenever you reach a point you need to reproduce, move, or archive.

**If NanoScope crashed.** Every launch writes a start line to
`~/Library/Logs/NanoScope/nanoscope.log` (Windows: `%LOCALAPPDATA%\NanoScope\Logs\nanoscope.log`)
naming the build and the process number (pid), and a *clean exit* line with the same pid when
NanoScope quits normally.
- A start line with no matching *clean exit* line means that session crashed or was force-quit.
- After a crash the log usually ends with *Fatal Python error* (on Windows, *Windows fatal
  exception*) and the place in the program where it happened.
- A *Fatal Python error* after the clean exit line means NanoScope crashed while shutting down,
  after its window had closed.
- A nonzero `rc` on the clean exit line means it stopped on an error it reported, shown above that
  line.

Send `nanoscope.log` and `nanoscope.log.1` with any crash report. Before relaunching after a crash,
copy the recovery folder (`~/Library/Application Support/NanoScope/Recovery`) if the work matters.

---

## 11c. Complete analytical projects — Stage 3

### Named figures and project format v13

Analysis Explorer keeps separate named figures for Distributions, Distribution summaries,
Comparison figures, Event waveforms, Noise spectrum, I-V / conductance, Voltage dependence and
Subpopulations. A new figure is named after its type (*Noise spectrum 1*); figures saved before
this version keep the names they were saved under (*Noise 1*, *I–V 1*, *Voltage series 1*). Create
another figure of the same type, rename it, or duplicate its settings and saved result. Editing
one does not change another. A duplicate starts with its own empty Undo history. Delete removes
that live figure; **Restore deleted** remains available until the project closes. Existing
snapshots and compositions remain independent of the live figure that produced them.

Each figure retains its sources, pending controls, applied result, typed wording, appearance,
axis pins and saved view. Leaving a figure or saving the project does not run **Update plot**.
Inactive figures remain in the project even when their editor is unloaded. Reopening displays
saved results without repeating analysis; a missing recording does not silently select a
replacement. Undo histories remain session-only. New snapshots retain the applied figure state;
pending changes belong to the live figure until Update plot commits them.

**Every new project save uses format v13. Older NanoScope builds cannot open a version 13
project.** This build continues to read projects from versions 1–12. Opening an older project
converts its supported analytical pages in memory and leaves the original file unchanged;
unsupported figures and their resources remain carried in the project.

The first save over a v12-or-older file offers **Save and convert**, **Save a copy**, and
**Cancel**. Save and convert retains an exact, verified original beside the project as
`<project>.v12.bak`. An existing matching backup is reused; an unrelated backup is retained and
a numbered name is chosen. The save reports the backup's actual path. Save a copy to a new name
leaves the original untouched, and Cancel writes nothing. Saving still checks for another
writer's changes before replacing the target.

The replacement is written to a temporary sibling and reopened before it is installed. Figure
payloads, unknown fields, tables and blobs are compared with the captured workspace. A failed
write or verification leaves the existing project unchanged, keeps the unsaved mark, and does
not retire its recovery checkpoint. Recovery remains a separate safety net, not project autosave.

### Earlier analytical project formats

Project format v11 made the ordinary `.nanoscope` file a complete analytical project, and v12
(below) keeps that design. It saves the
durable session underneath the analysis windows and the project-owned analytical workspace: live
analysis-panel configuration, plot/source choices and styling, exact PCA and clustering outputs
with their preprocessing and random seeds, complete subpopulation reports, PSD and comparison
analysis, density-figure choices, and the selected ML-model path plus a content fingerprint. Raw
recordings and model bytes remain external files rather than being copied into the project.

The important distinction is between a **saved result** and a **redrawn view**:

| After a v11 or v12 reopen | What happens |
| --- | --- |
| PCA, clustering, subpopulation, PSD, I-V and voltage-dependence numbers | Restored from the saved snapshot. NanoScope does not silently run them again. |
| Histogram bins, scatter/KDE geometry, contours, fitted-line drawing, captions and plot widgets | Redrawn from saved structured data and settings. |
| A missing or changed recording/model | Named as missing, changed, or stale. The saved result is retained where it can stand alone; no replacement analysis starts automatically. |
| **Refresh** or **Run…** | Explicitly computes a new result and marks the project unsaved. |

Legacy v11/v12 Population Plots artifacts preserve a KDE's recipe but do not store its sampled
density grid. After a reopen such an artifact shows **Press Plot to recompute** instead of silently running the KDE. An applied scatter
fit (Linear, Power law) is not recomputed either: the reopened Scatter shows its points with **Plot
●** and a note in Details, and pressing **Plot** draws the line and its fit label. A histogram fit
is drawn from the saved fit with every number it had: all parameters, n, BIC, and the KS statistic
and verdict saved with it. The Event Density view does store and restore its frozen count grid and
physical bin edges. New v13 figures also retain sampled Distributions curves and frozen source
frames when present, so an already drawn result can be restored without recomputation. An older
file cannot acquire samples it never stored merely by being converted.

**Plot presets and templates travel with the project.** Your appearance presets, Distributions
templates and window templates are kept on this computer. Save Project also writes a copy of all of
them into the project. When the project is opened, on this computer or another, the ones the
computer does not have are added to it and the banner names them:

- A preset or template the computer already has is never replaced. If one of the same name has
  different settings, the project's copy comes in as *Name (from project)* and yours is unchanged.
- One this version cannot read (saved by a newer NanoScope, or damaged, for example holding NaN)
  is not added and the banner names it. It stays in the project and is saved back with it, and the
  project still opens.
- A Distributions template with the name of a shipped one comes in as *Name (from project)*, so
  it can be picked beside the shipped one.
- Adding them does not mark the project unsaved. Deleting one later still asks first, and a
  project saved earlier keeps its own copy.
- A computer with no presets or templates writes no copy. The copy is an optional section of the
  analytical workspace and needed no format change of its own. Current saves use v13; earlier
  v12 projects carried these copies too.

**Project format v12** adds, inside the same workspace, the Distributions KDE overlay and
Event-count heatmap settings, the Noise spectrum's spectrogram colour limits and log-frequency
axis, and the Event waveforms ensemble's band, extremum alignment and Events subset. A v11 app
(the 2026-10-31 and 2026-11-01 releases) would have opened such a project, shown a heatmap as a
histogram and an extremum-aligned ensemble as *start*, and dropped those settings on its next save;
the v12 gate made those builds report that the project needed a newer NanoScope instead. The
v13 gate now protects independent figures in the same way. Older recovery scanners retain a
newer-format recovery copy as unreadable rather than deleting it.

Older projects will continue to open with empty defaults for the new analytical blocks. The reverse
is intentionally refused: an app limited to an older project version (v10, or v11) must tell you a
newer project needs a newer NanoScope instead of opening it and stripping fields on the next save. The full implementation and
test contract is in [STAGE_3_ANALYTICAL_PROJECTS.md](STAGE_3_ANALYTICAL_PROJECTS.md).

---

## 12. Exporting

Current project routes: **Export ▾ > Snapshot to Figures…** freezes the displayed result and
lineage; **Snapshot details…** opens saved details. Save Project persists those entries. A Snapshot
is not the live figure's editor. Compositions use frozen panels; shared panel-letter styles preserve
typed letters, positions and explicit typography. Refresh the preview before saving a changed layout.

**Export selected figures…** processes a selection of live figures, Snapshots and compositions
serially without running Update plot or fitting. Review its filename/size plan and completion
report. **Style canvas (Native if unset)** follows each pinned style's physical dimensions; a missing
requested named column width is reported, not guessed. Explicit Native/physical sizes and PNG DPI
remain available. Single export starts with style canvas dimensions only when supplied. Font
fallback is reported for the installed fonts; inspect actual PDF/SVG/PNG output at intended size.
A style preset or synthetic preview is not proof of journal compliance. Bundles keep image, raw
numerical context and display metadata together; a preceding image export does not change a
bundle's frozen native geometry.


- **File ▸ Export ▸ Export events…** — the current detection's events to CSV (accepted rows), plus a
  `<name>.meta.json` sidecar naming the detector, the preprocessing chain, the **open-pore
  estimator** (`baseline_method`, its windows, and a `baseline_fingerprint`) that produced the
  amplitudes, **and the clock the times are on.** The 20-column analysis schema is frozen; the
  standard exported CSV carries 25 columns — those 20 plus `orig_start_idx`,
  `orig_end_idx`, `added`, `source` and `review`. Optional curation fields may add columns;
  the sidecar's `columns` list names the columns actually written. A new column is
  therefore not where the origin can go, so it goes in the sidecar: a top-level `t0_s` plus a
  `clock` block giving `columns_clock`, the columns it applies to, `t0_s_known`, and the same
  sentence the on-screen column header shows — *"add t₀ = 1154.9909 s to a number here to find
  it on the trace."* That matters on a windowed load:
  `t_start_s` is seconds from the first *loaded* sample, so two exports taken from two windows of one
  recording date the same physical event differently, and `t0_s` is what reconciles them. There is no
  import path that can re-attach a clock afterwards — the CSV is a one-way handoff. Where the writing
  surface had no origin to give, `t0_s_known` is `false` and the note says the times cannot be placed
  on the trace axis; it is never silently filled in with 0. The CSV and its sidecar land together or
  not at all — a table from today beside a sidecar from last month is not a partial export, it is an
  export with a confidently wrong provenance record. CSVs exported before that sidecar existed cannot
  be repaired in place — see `docs/RELEASE_NOTE_BASELINE.md` for the note to attach to them.
- **Old measurements ▸ Export CSV…** (Manual tab) — the old manual-measurement list, **32 columns**, including
  kurtosis, the amplitude method, and four provenance stamps that make a pooled table safe to read
  downstream: `units`, `cal_gain` and `cal_offset` (the calibration each row was measured under — a
  table may legitimately mix pA and nA rows from different recordings, and these are what tell them
  apart) and `t0_s` (the instrument-clock origin of that row's recording, so `t_start_s + t0_s` is
  the instant the trace axis showed). For a segment, `t0_s` is where the segment starts on the **parent**
  recording's clock, not the 0 the app rebased the segment's own axis to. `NaN` in any of them means *unknown* — a row
  saved before the column existed, or a recording with no time base — and never 0. An older list,
  restored from a project written before a column existed, is coerced onto the current header on the
  way out rather than exported short.
- **File ▸ Export ▸ Export events for training…** — the current event table as regions/labels for the
  StudentModel notebook or another external trainer: one row per selected event with accepted,
  added, and structured `label_*` columns, plus a provenance sidecar that records the selection and
  makes the preprocessing that produced the regions recoverable. The first dialog offers **Reviewed
  decisions (recommended)** (human positives and negatives), **Accepted candidates** (which may
  include untouched rows), and **All raw candidates** (including automatic detector rejects).
  A Reconciled export carries its membership/matching provenance too, and unresolved `|` label
  conflicts raise a warning whose default is Cancel.
- **File ▸ Export ▸ Export sub-state levels…** — the levels found by **Analysis ▸ Fit sub-state
  levels**, one row per level of each accepted event, plus a provenance sidecar naming the CUSUM
  parameters. When the selected current channel has a detection, it writes that channel's levels and is
  greyed until they have been fitted. Selecting a current channel that has no detection leaves the
  command as it was, so it can still write another channel's levels; the status bar names the recording
  it wrote. Events rejected after the fit are left out, and the status bar says how many. The export
  marks its levels stale, on the status bar and in the sidecar, when they or the detection they were
  fitted on were measured under another gain or offset than the channel has now.
- **File ▸ Export ▸ Export density figure…** — every open recording's detected events as 2-D KDE contours
  (dwell vs amplitude) with marginal densities: the comparison figure for several molecules or
  several voltages on one pair of axes. Amplitude can be depth in pA or fractional blockade ΔI/I₀,
  which is gain-independent and therefore comparable across recordings. It is saved the way the
  report figures below are, with the same fonts.
- **File ▸ Export ▸ Generate Report figures…** — standard figures (matplotlib) for the current analysis, each as
  PDF + PNG with a source-data CSV sidecar. The PDF's text is embedded as TrueType fonts (Type 42), not
  as matplotlib's default Type 3 glyph drawings. Both files set the text in Arial; a character Arial
  does not have (the subscript zero of ΔI/I₀, the superscript minus of s⁻¹) is taken from the next of
  Helvetica, Liberation Sans, Arimo, TeX Gyre Heros and Nimbus Sans that is installed and has it, and
  last from DejaVu Sans, which matplotlib brings with it. On a computer without Arial, the first of
  those that is installed sets the text, and DejaVu Sans when none is. Literal Greek and ms labels
  use that same font stack. Any retained mathematical notation uses its configured math font,
  embedded separately when needed. **Each figure's three files land together or not at all**, so a
  figure can never disagree with the numbers beside it. So does the export as a whole
  against anything environmental: a permission or disk error while staging, or a failure at the
  moment of commit, writes nothing and tells you the folder is exactly as it was. What is *not*
  all-or-nothing is one bad figure — a figure that fails while being rendered (an invalid label
  carried out of the data file, say) is withdrawn from the staged set and named with its real error,
  and the healthy figures still commit. In builds before this one one bad title sank the whole export
  and the dialog blamed the environment. Either way, if a figure could not be built or rendered and a
  file of that name is already on disk, you are told **which files under this base name are left over
  from an earlier export**, with their dates — including when *every* figure failed, which is the
  case where the most is stale. It refuses a table whose sample rate is stale, as **Export
  events…** and the training and sub-state exports do (*Nothing was exported — re-run detection
  under the declared rate first. …*), and a table stale on its calibration or open-pore estimator
  is named on the status line rather than exported in silence.
  A saved fit that no longer describes the table is not drawn: that histogram is refit afresh, and
  the status line says why (§9a). This includes a fit of another quantity (a Distributions fit of
  `depth_pA` on the dI/I0 histogram), a fit made on another table of the recording, and a
  Distributions fit over a typed Fit range: that histogram gets the table's saved whole-column fit,
  or is fitted afresh. A project saved by an earlier version keeps the ranged fit it saved;
  refitting the column replaces it.
- **Analysis Explorer ▸ Export ▾ ▸ Export current figure…** — the plot that is actually on screen, including
  companion axes such as density marginals and spectrogram colour bars. The Distributions page
  exposes the same choices from **Export ▾**. This is distinct from the standard report generator
  above: it keeps your current view and styling. Distributions exports its main axes by default;
  explicitly enable **Include residual panel** in the preview dialog to include the displayed
  residual strip. Physical PNG exports embed resolution metadata, PDF uses a vector page, and SVG
  records mm dimensions without changing its viewBox. In an SVG the text stays text (in Comparison
  figures and the study figure editor too, where a typed sub- or superscript is written glyph by
  glyph) and no font is
  embedded: every text element names the font the figure is drawn in, followed by stand-ins (for
  Arial: Helvetica, Liberation Sans, Arimo, TeX Gyre Heros, Nimbus Sans, then the generic
  sans-serif; Times New Roman and Courier New have lists of their own that end in serif and
  monospace, and so does the stand-in that a computer without them draws them in, such as Liberation
  Serif or Liberation Mono (it is named first, then its family's list); any other family is followed
  by Arial's list), so a viewer without the first one falls back to the next. The font the figure is
  drawn in is the one you chose or, when this computer does not have it (**Figure fonts**, §10), the
  first of its substitutes that it has: an SVG exported here names Arial first for a figure set in a
  Calibri this computer lacks, and also for a figure whose font was never chosen, which is drawn in
  Arial. A family you picked is named first even when it is the application's own font (Segoe UI on
  Windows). Text that has no font of its own, such as the grey message a plot shows instead of data,
  is drawn in the application's own font: its SVG names that family, or Arial when it is a private
  system face (a name starting with a dot, as the Mac's is), never the private face itself. An SVG
  exported from a saved Figures row (**Export ▾ ▸ Figure…** or **Bundle…**) carries the
  text it was saved with: a figure saved by an earlier version of NanoScope has the single font
  family per text element it was captured with, and one saved by this version has the lists. The PDF
  embeds the fonts it draws with. Sizing scales the entire canvas, including text and lines: inspect
  readability at the final printed size.

- **Analysis Explorer ▸ Export ▾ ▸ Save figure bundle…** — one atomic ZIP containing the current PNG and
  vector SVG, `data.csv` (17-digit numerical precision), lossless `data.parquet` (including dtypes,
  missing values and index), `config.json`, `provenance.json` and a checksummed `manifest.json`.
  Ordinary numerical Parquet columns remain native numbers. Heterogeneous object fields (such as
  integer event IDs mixed with empty summary cells) use explicitly tagged scalars identified by
  the `nanoscope.figure_table_codec` Parquet schema metadata; NanoScope reconstructs their exact
  types. Python users can use `nanoscope.core.figure_tables.decode_figure_table` on the Parquet
  bytes to restore tagged fields without starting the GUI. The CSV remains directly readable.
  A number JSON cannot hold (the detection's polarity ratio is infinite for a recording with no
  upward events) is written in `provenance.json` as `{"__nanoscope_workspace_value__": "float",
  "value": "inf"}` (`"-inf"` and `"nan"` likewise), the spelling a project uses inside its saved
  figures, so the file stays valid JSON.
  A checksummed `rendering/figure.qpic` preserves the
  frozen vector drawing commands for faithful PNG/PDF rendering, including clipping and backgrounds.
  Additional analytical tables/resources referenced by the configuration are included. Nothing
  is recomputed. Bundles are self-contained exports, not raw-recording archives or project files;
  use `.nanoscope` to resume work. Select a saved Figures row and choose **Export ▾ ▸ Bundle…**
  to export the same bundle without live recordings. Residual inclusion is explicit when capturing a live figure;
  a saved figure keeps the panels captured with it.

**Presentation controls.** Every hosted analytical page exposes **Format** and the toolbar's
**Style ▾** menu, with opt-in built-in and reusable saved looks. Shared settings are saved with project workspaces;
style edits and reopening saved figures do not rerun fits or analyses. Existing automatic units,
source/category colours and full scientific warnings are retained. The main preview is scaled to
fit the dialog. An optional approximate print-size view uses reported screen DPI but is not calibrated.
The physical-size print check estimates measurable SVG text/strokes and explicitly lists unsupported
content; it is not a guarantee against clipping, hidden annotations, or journal noncompliance.
Interactive exports freeze their picture
before showing the preview, so a background result finishing during the dialogs cannot change the
approved image. Large marker plots may take time to prepare their vector snapshot; a warning allows
you to cancel without dropping points. Inspect the exported figure at its final
printed size; journal-specific requirements are still your responsibility.

The numeric-data export commands remain separate:

- **Analysis Explorer ▸ Export data (CSV)…** — the exact numeric values behind the
  visible plot, rather than a recomputation from its controls. Depending on the page this includes
  histogram bin edges, scatter/event identities, ensemble traces, spectral grids, fitted curves,
  excluded points, source identity, settings, warnings, and analysis provenance. An empty view is
  refused instead of producing a plausible-looking header-only CSV. Event ensembles and
  spectrograms are exact long-form tables; above 250,000 rows NanoScope refuses the interactive
  export before allocating it, explains the event×point or frequency×time size, and tells you to
  lower **Ensemble › Points** or shorten the analysed **Segment**. It never silently samples the
  displayed result. On Event waveforms the detection's whole provenance is the `provenance_json`
  column; it is the same on every row and tens of kilobytes long, so it is written on the table's
  first row only and every other row's cell is empty. The Distributions page calls this
  **Export plot data…** under **Export ▾**.

Every export replaces its target the same way a project save does: staged beside it and moved into
place, so a failure leaves the previous file whole rather than truncated.

**Because a replace installs a new file, the app tells you what that changed about the *file*.** Two
things an atomic replace cannot preserve, and it says so at the moment it happens — the only moment
it can, because the replace leaves no trace of either afterwards:

- **Hard links.** *"events.csv had 1 other name(s) on this disk (hard links). Saving replaces the
  file rather than editing it in place, so those other names still hold the PREVIOUS contents. Delete
  and re-create them if you rely on them."* If you hard-linked an exported CSV into a manuscript
  folder, curated two events and re-exported, the manuscript copy is now the **old** table.
- **Symlinks.** *"'current.nanoscope' is a link to /analysis/2026-08-24/run.nanoscope; that file was
  written, and the link still points at it."* The write landed on the destination, not on the name
  you typed.

This is now the default for every writer, not an opt-in the project save alone used: the events CSV
and its sidecar, every exported figure, and image/data export on all five live plotting panels. The
note appears as a small dialog titled after the command — *Export events*, *Export figures*, *Save
plot image* — scoped to the files that command just wrote, and said once per file per session. An
ordinary save of an ordinary file says nothing at all; silence here means *nothing unusual*, not
*not checked*.

And because nothing is written until rendering or CSV generation succeeds, a failed plot export no longer claims
"the file was not created" over a file that is sitting there. It tells you the file in that folder is
the **earlier** export, with the date it carries, untouched but now older than the figure on screen.

**The overwrite prompt names every file, not just the one you typed.** A figure export writes up to
twelve files under one base name, and an events export writes a `.meta.json` beside the CSV; the
prompt lists whichever of them already exist. **Cancel is the default** — pressing Return or Escape
keeps your files, and replacing them takes a deliberate click on **Replace**. In builds before this
one Return meant Replace.

---

## 12a. A complete worked example

The manual's historical **Walkthrough 5 — ML detection, replicated step by step** records a full analysis
on the three apo-ferritin reference recordings — open-pore measurement, ML detection with a Keras
student model, scatter, KDE, histograms with fits, PSD, PCA and GMM/t-SNE/UMAP substructure — with
the exact numbers this bench produced, screenshots of every surface, and the three traps a
first-time user hits (wait for the proposal before Apply; detect before switching recordings; read
the fit's KS verdict in Details before quoting its parameters). Its model, preprocessing and
dependencies must match before its counts are treated as replication checks. The current local
environment records a TensorFlow/Keras requirement mismatch; this manual refresh does not resolve
or validate those ML dependencies.

The updated manual also gives a current Schmitt apo-ferritin recipe with recording-specific
Automatic proposals and explicit10ms post-detection merging:881/239/984 accepted events at
−500/−600/−700mV, respectively. Its nine native population figures, editable amplitude example,
and generator-assisted reference examples distinguish numerical replication from seven custom
Matplotlib layouts. These were generated by current engines/offscreen renderers, not a desktop
GUI benchmark; retain the exact input files and unverified instrument-scale qualification.

## 13. Keyboard shortcuts

| Shortcut | Action |
|---|---|
| Ctrl+O | Open file |
| Ctrl+S | Save project |
| Ctrl+Shift+S | Save project as… |
| Ctrl+W | Close current recording (Windows: Ctrl+F4) |
| Ctrl+Q | Quit NanoScope (on Windows: **File ▸ Quit**) |
| **Ctrl/⌘+Z** | **Undo the last change — to the event table on screen or its Detection / ML / Baseline settings, the measurement list, or the calibration, time base or acquisition bandwidth of the recording on screen (§9b)** |
| **Ctrl+Shift+Z / ⇧⌘Z** | **Redo it** |
| Ctrl+D | Run detection with the detector chosen in the Detect tab |
| **Recording tab:** Ctrl/⌘+Return / Enter | Commit the field you are typing in and press **Apply** (nothing while Apply is greyed out) |
| **Signal & Detect tabs, Preprocess workspace:** Ctrl/⌘+Return / Enter | Commit the field you are typing in and press the run button (**Detect**, or in the two tabs **Run ML detection** with the ML model chosen), the same click with the same questions (nothing while it is greyed out; nothing in the Manual tab) |
| **Ctrl+I** | **Open the Event inspector** |
| **Ctrl+G** | **Open the Event gallery** |
| **Ctrl+M** | **Add the current cursor region as a hand-made event in the table named beside the Add button (Schmitt, CUSUM, Manual...); works from any tab; refuses on Reconciled** |
| **Ctrl+Shift+E** | **Add events on or off (View ▸ Drag adds an event): while it is on, a drag across an event that fits both edges adds it (one Undo step); a double-click on an event adds it; Option-drag box-zooms** |
| **Ctrl+Shift+M** | **Detect ▸ Measure event on or off** |
| **Trace focused: C** | **Catch the event under the pointer and fit both edges** |
| **Trace focused: S / F** | **Put the start / finish edge at the pointer, fitted (Shift+S / Shift+F: exactly)** |
| **Trace focused: D** | **Add the mask as an event (Return and Enter too); Shift+D adds and moves to the next window** |
| **Trace focused: G / Shift+G** | **Next / previous window at the current zoom** |
| **Trace focused: X / Esc** | **Discard the mask (Esc first cancels a draw in progress)** |
| **Trace focused: E** | **Add events on or off** |
| **Trace: right-click** | **Add event here, Add the selection as an event, Discard the selection, Delete this hand-made event, Drag adds an event** |
| **Plot: click text** | Select an editable element in Format and show its mini toolbar; click empty plot to deselect |
| **Plot: double-click text** | **Edit it in place (Return keeps it, Esc cancels); right-click for Text style… and Axis properties…** |
| **Ctrl+Shift+F** | **Open the Preprocess workspace** |
| **Preprocess / Filters & drift:** Ctrl+1 / Ctrl+2 / Ctrl+3 | Time / Spectrum / Response preview tab |
| **Explorer plot pages:** Ctrl/⌘+1 / 2 | Data & analysis / Format inspector tab (shows controls only; never runs an analysis) |
| **Explorer plot pages:** Ctrl/⌘+Return / Enter | Commit the focused field and Update plot |
| **Preprocess / Filters & drift:** Ctrl/⌘+Z / Ctrl/⌘+Shift+Z | Edit ▸ Undo / Redo without leaving the window (a field you are typing in keeps them for its typing) |
| Ctrl+0 / trace-focused Home / **Full** button | Reset zoom to the complete trace |
| Ctrl+← / Ctrl+→ (or Alt+← / Alt+→) | Zoom Back / Forward (view history; greyed out in the View menu when there is nowhere to go) |
| **Ctrl/⌘+J** | **Go to event…: select an event by its ID and zoom the trace to it (in the Event inspector's own window: its ID…)** |
| **Ctrl/⌘+Shift+J** | **Go to time…: centre the trace on a time as its x axis reads it (the clock its label names), zoom kept** |
| Ctrl+E | Centre the view on the current selection |
| **Trace focused: Shift+← / Shift+→** | **Scan to the previous / next view at the current zoom, with 10% overlap; carry active Measure cursors with it** |
| **Trace focused: Shift+↑ / Shift+↓** | **Zoom in / out one incremental step around the pointer (the centre when the pointer is off the trace)** |
| Double-click trace | Place/activate a Measure mask at the click, capped at 20% of the visible view; with Add events on (E), catch the event there and add it |
| Wheel / two-finger swipe on trace | Vertical notch or swipe moves the signal up or down; horizontal notch, Shift+wheel or horizontal swipe slides the view along time (a swipe keeps the axis it started on) |
| **Event inspector:** ←/→ | Previous / Next event |
| **Event inspector:** A / R / Space | Accept / Reject / toggle (then the next event of the filter when **Advance after decision** is on) |
| **Event inspector:** T | Centre the main trace on the event on screen |
| **Event inspector & Event gallery:** Ctrl/⌘+U | First unreviewed event / tile of the current filter |
| **Event inspector:** Ctrl/⌘+Z / Ctrl/⌘+Shift+Z | Undo / redo on the main window's history, without leaving the inspector (docked: Edit ▸ Undo / Redo themselves; an advance is still walked back) |
| **Event inspector & Event gallery:** Ctrl/⌘+S | Save the complete project through the same writer as File ▸ Save Project (docked inspector: File ▸ Save Project itself) |
| **Event inspector & Event gallery:** Ctrl/⌘+Shift+S | Save the complete project under a new name |
| Ctrl/⌘+Shift+R | Show / hide the Results panel (event table, Summary, Fits, Detector score) |
| **Event table:** j / k | Next / previous row |
| **Event table:** a / r / f | Accept / Reject / flag the current row |
| **Event gallery:** A / R / Space | Accept / Reject / toggle every selected tile (a single tile moves to the next one when **Advance after decision** is on) |
| **Event gallery:** PageDown / PageUp | Next / previous page |
| **Event gallery:** Home / End | First / last page |
| **Event gallery:** Ctrl/⌘+Z / Ctrl/⌘+Shift+Z | Undo / redo on the main window's history, as the **Undo** and **Redo** buttons do |
| **Plot windows:** Ctrl/⌘+Z / Ctrl/⌘+Shift+Z | Undo / redo the plot's own history — its appearance, whatever the page's inspector shows (including the retained Study/Report editor); in Distributions, the whole plot recipe. Never Edit ▸ Undo (§10) |
| **Plot windows:** right-click a plot | Reset view, Zoom back / Zoom forward and the page's exports. No key is bound to them; ⌘Z stays the plot's Undo (§10) |
| **Event inspector & Event gallery:** 1–9 | Apply the matching label from the palette (**Events ▸ Event labels…**) — same digits, same meanings, in both windows |
| **Event inspector & Event gallery:** custom one-character label hotkey | Apply that palette label (reserved and duplicate keys cannot be saved) |

---

## 14. Known limitations & caveats

- **Element support differs by renderer.** Comparison/Study/report surfaces expose their supported
  text and series targets through Format. An unsupported element/property remains unavailable.
  Inspect font fallback and literal text in the actual PDF/SVG export; selecting an element does
  not add editing controls to the exported artwork.
- **Historical event-count heatmap caveat:** the September 11 audit found transposed bin
  coordinates despite correct counts/marginals. Current code has an explicit image-axis convention
  and passed all eight asymmetric-bin live/frozen/project-reopen/export tests on November 3
  development source `9ddafefa`. Older screenshots remain historical. Event-count maps are distinct from KDE probability density.
- **Background sub-state fits use frozen inputs.** Cancellation or a changed source, event table,
  calibration, sample rate, parameters or provenance can prevent a pending fit being installed.
  Review the message; do not assume a finished worker implies a current result.
- **Reference/filter restore safety is deliberate.** A malformed or missing applied reference
  recipe blocks analysis rather than silently using Automatic. An unreplayable stored filter
  does not silently remeasure raw samples. Resolve the reported source problem; original
  measurements and curation remain the record of the saved analysis.

- **Reconciliation Preview currently runs synchronously.** The legal candidate and edge caps keep
  ordinary previews bounded, but there is not yet a truthful mid-computation Cancel button. Review
  the source sizes before reconciling an unusually dense detector output.

- **No universal reference choice.** For Automatic, inspect a recording-specific proposal;
  for supplied modes, document the independent current or identified intervals. Neither a
  passing health check nor user confirmation certifies physical open-pore identity.
- **An event sitting within one base window of a genuine conductance step gets an overstated depth,
  silently.** Measured on a synthetic gating pore: 205 pA against a true 120 pA (1.71×), with an
  empty `flag` and every one of the nine Baseline health checks reading `ok`. Every gating pore has
  these. Detecting the step itself is not implemented; on a gating pore, check depths near the steps
  by hand.
- **The open pore is *chosen*, not certified** (§5a). The estimator calls the level the recording
  spends most of its time at the open pore. That is its whole rule, and no check in the Baseline
  health block reads the physics that would confirm it — so a pore that is *blocked* most of the
  time can be measured upside down. Where it opens for more than about a tenth of the recording, for
  about 50 ms or longer at a time, or for more than about a quarter of it in any stretches, the run
  stops and asks (§6). Below that it does not: on a synthetic pore blocked 81 % of the time that opens
  for 20 ms or less (open 100 pA, blocked 60 pA) the baseline is 60.04 pA, the median ΔI/I₀ 0.665
  against a true 0.400, and the events are reported as "enhancement"; 90 % and 95 % blocked read the
  same way. A recording that visits two
  conductance levels raises a standing advisory naming both levels, how much of the recording each
  holds, and the implications for ΔI/I₀. These are interpretations, not a certification of the
  open pore. A deliberate new reference/detector run can change noise, polarity, boundaries,
  depth and counts. **Compare with the current you independently know for this recording**;
  supported Schmitt/CUSUM workflows can use that signed current or selected open-pore intervals.
  Preview first, then Detect explicitly and retain the previous project for comparison.
- **The false-positive *rate* is not estimated at all** (§6). The AAFT surrogate is not a valid null
  on a real pore, so the control refuses a percentage and reports the event-free count instead.
  Discard any FDR percentage from an older build rather than rescaling it. The lower bound it does
  report, `n_event_free`, is **one draw from a wide distribution, not a count** — four identical
  unseeded runs on the −600 mV recording returned 52, 55, 66 and 52. It is now seeded from the
  recording's own bytes and the settings being measured, so pressing the button again reproduces the
  same number and the seed is stamped into the result. That makes it citable, not meaningful: quote
  it as a lower bound, and do not read a change in it as a change in the pore. The control runs the
  selected detector and its readout names it; Sweep threshold and Recovery map are Schmitt only.
- **CUSUM fires on correlated noise** (§6). Its `h` assumes independent samples, so a low-pass
  filter or 1/f noise raises its noise firings: on synthetic noise with no events (20 s at 50 kHz,
  30% 1/f, default `k` and `h`) it returned 27 rows unfiltered and 509 with a 5 kHz Bessel
  low-pass. Every CUSUM run reports its opposite-direction count and raises an advisory when that
  count is material; the remedy is a larger `h` or `k`. On a 60 s apo-ferritin recording the
  default settings gave 707 rows with 810 opposite-direction detections, and `h` 224 left 259 rows
  with 17. The count is an estimate, not a rate, and an upper bound when events really
  run both ways. With High-pass on it is not a noise estimate, because the far edge of each event
  also fires in the opposite direction, and a CUSUM Null control is refused until High-pass is
  off. Under CUSUM the Null control's event-free count is a weak lower bound, because
  the stretches it cuts out include CUSUM's own noise firings. There is no CUSUM threshold sweep
  or recovery map, and no correction is applied to `h`. **Suggest settings…** (§6) measures
  CUSUM's false events on the recording's own noise at a range of `k` and `h`, and proposes, of the
  pairs that stay at or under a limit you name, the one that finds the most planted events (within
  one point, the pair nearest the form's); it changes nothing until you press Use these values.
- **A very short segment gets a worse baseline, and says so** (§5a). Below about 2,000 samples the
  clamped estimator degrades; below the base window (5,000 samples at the default and 50 kHz) it is
  clamped at all, and the provenance records that. Do not compare depths from a few-event segment
  against the parent recording's.
- **Six `.keras` models cannot be loaded** — not by this app and not by any Keras 3 install: their
  `Lambda` layers are refused by `safe_mode`. Re-export them from the training notebook the way the
  working ones were re-exported.
- **Current-gain calibration is deferred.** Absolute pA/nA (depths, conductance) are only physically
  correct once you set the current-channel gain in Calibration. Detection, dwell, and distribution
  *shapes* are unaffected.
- **Crash recovery is not a project save or a backup.** NanoScope keeps a private, bounded emergency
  checkpoint (§11b), but a durable or shareable analysis still requires **File ▸ Save Project**
  (⌘S). Closing and choosing **Discard** moves the unsaved recovery data to the recovery folder's
  **Discarded** folder, which keeps it for 7 days. A project or recovery copy written by this build
  (project version 13) cannot be opened by older builds limited to versions 11 or 12. This build
  still reads earlier projects; converting an original on explicit Save keeps the verified backup
  described in §11c.
- **`CPYA`-variant ABF files** cannot be read; they are refused with a specific message.
- **Legacy TDMS** files declare no sample rate → the x-axis is in samples and detection is disabled,
  until you declare the rate under **Inspector ▸ Recording ▸ Sample rate / time unit…** (§2).
- **Raw-Volts TDMS** channels are stored as Volts; they need a gain to become current, so they are
  not auto-classified as a current channel.
- **High-pass is localization-only in new Schmitt/CUSUM runs, not consequence-free.** The event
  table's baseline, depth, fractional depth, mean/max deviation and SNR come from the equivalent
  no-high-pass branch, but start/end, dwell and rise/fall retain high-pass-derived boundaries, and
  those boundaries set ECD's integration limits. Review candidates when the cutoff approaches the
  event bandwidth. Legacy high-pass results remain candidate-only and should be re-run. Use
  Baseline drift when you need quantitative drift removal without this boundary dependence;
  **ASLS** baseline flattening is weak at default parameters — prefer block-median/percentile.

---

*NanoScope is developed for solid-state nanopore / resistive-pulse work (not Oxford Nanopore DNA
basecalling). See [ARCHITECTURE.md](ARCHITECTURE.md) for the design.*
