(signals)=
# Other signals

MACAW can place signals recorded alongside the interaction on the recording's clock (functional near-infrared spectroscopy (fNIRS) stored as SNIRF files, streams recorded with Lab Streaming Layer, tables other devices export, physiological recordings stored as BIDS stores them, and the coherence between participants that nirspipe computes), show them under the video, and export them beside the behavioural measures. It does not preprocess or analyse the signals: filtering, motion correction, the general linear model and coherence between participants remain with dedicated software such as nirspipe. Any stage of a file can be shown, from the raw intensities to the cleaned haemoglobin series.

The feature is installed with `pip install "pymacaw[signals]"`.

## Listing the files

The files are listed in `signals.csv` in the project folder, one row per file, with the columns `recording`, `person`, `stage` and `file`, and, for XDF files only, `stream`.

```text
recording,person,stage,file
dyad01,parent,raw,../nirs/sub-p01_task-play_nirs.snirf
dyad01,parent,preproc,../nirs/derivatives/sub-p01_task-play_desc-preproc_nirs.snirf
dyad01,child,raw,../nirs/sub-c01_task-play_nirs.snirf
```

With both caps streamed to one XDF file, the two rows name the streams:

```text
recording,person,stage,file,stream
dyad02,parent,raw,../lsl/dyad02.xdf,NIRS parent
dyad02,child,raw,../lsl/dyad02.xdf,NIRS child
```

A file is one of five kinds:

- a SNIRF file (`.snirf`);
- an XDF file (`.xdf` or `.xdfz`), as LabRecorder writes it for Lab Streaming Layer (LSL); one file holds several streams, and a row names in `stream` the stream of numbers it means, by the stream's name, or by its `source_id` where two streams share a name, as when two identical devices recorded a pair. A file with a single stream of numbers needs no `stream`. Streams of text, or of numbers whose type names markers or triggers, are the events of every stream in the file and need no row;
- a table another device exported, as `.csv` or `.tsv` (either may be gzipped), with a column `time` in seconds on that device's clock, a column for each channel, and optionally a column `event` (or `marker`) naming events: an event starts at a row whose text differs from the row before, so a trigger code held for several rows is one event, and an empty row or a 0 is none; columns holding no numbers are left out and listed in the quality report;
- a continuous recording stored as the Brain Imaging Data Structure (BIDS) stores physiological recordings, `*_physio.tsv.gz` (or `*_stim.tsv.gz`) with its JSON file beside it, which gives the columns, the sampling rate and the start relative to the run; the run's events file beside it (the same name without the `recording` label, ending in `_events.tsv`) gives the file's events, named by `trial_type`, else by `value`; a file so named without a JSON file beside it is read as a table;
- the coherence maps that `nirspipe-hyper --wtc-save-maps` saves (`*_stat-wtc_relmat.npz`, with the JSON file nirspipe writes beside it), listed with `person` empty.

`person` is one of the project's roles; it is left empty for a file that belongs to the whole recording. `stage` is a free label such as `raw` or `preproc`, and a person may have several. A relative path is read from the folder of the table. The files stay where they are and are read once, by the step `signals.read`. Files intended for nirspipe should keep their BIDS names, since the export to nirspipe reads the participant, task and run from them.

## Placing a file on the recording's clock

{bdg-primary}`MACAW does this` {bdg-warning}`You do this`

The fNIRS device and the camera keep separate clocks. The step `signals.align` places each file on the recording's clock in one of two ways, and a person then checks the result.

**By the events the file marked.** Most recording software writes a marker into the file when the experiment sends a trigger, for instance at the start of each task. On the Signals page these events are drawn in a lane of their own, where the file's current offset puts them. To place a file by them, mark on the marks lane the moment the same event happens in the video, and give the mark the event's name, which the name field offers. Names are compared without regard to case, and `1` and `1.0` count as the same name. One mark is enough when its name occurs once in the file. When a name recurs, as with a trigger sent at every trial, the marks are paired where most of them agree, so only a few need to be marked; if they fit several places equally well, the file is flagged until a mark of another event, a look at the video or the IMU settles which. The file is placed at the mean offset of the pairs, and with three or more pairs spread over the recording a clock that runs at a slightly different rate is corrected along a line. The file is flagged when a pair lies more than 0.5 s from that offset, when a mark finds no event of its name near it, or when the IMU, where there is one, places the file more than 0.5 s elsewhere. Each file is paired on its own, so a file cut from a longer one takes its own offset, while a participant's SNIRF file with no event of its own paired, such as a processed copy whose events were renamed, takes the clock of the participant's file that was. A table is placed in the same way, by the events in its `event` column, and a BIDS recording by its run's events; two recordings of one run, such as a cardiac and a respiratory file, are each placed on their own, and since both take the run's events, a mark of one of them places both, while an offset set by hand is set for each. The streams of an XDF file share the clock of the computer that recorded them, onto which the recorder has already brought every device, so they are placed together by the file's events, and an offset kept or set by hand for one of them holds for all.

**By the IMU.** When a file has no marked event paired and the participant's files carry the readings of a gyroscope worn on the head (an inertial measurement unit, IMU, in the SNIRF file's auxiliary channels), the step finds the offset by itself: it compares how fast the head turns on the video, from the angles of the face (`face.au`) or, failing that, from the tilt of the head among the body points (`pose.kinematics`), with how fast the gyroscope turns, and places the file where the two rise and fall together. The match is then repeated in stretches of a minute to check that they find the same offset, and a clock that runs at a slightly different rate is corrected along a line. A participant's other SNIRF files take the same clock; a table keeps its own, since another device wrote it. The channels are found by name, `gyro` by default (`signals.gyro`). Some devices carry more than one IMU, for instance one on the cap and one in the unit worn on the body; the file is then left unplaced, the check lists the IMUs, and `signals.gyro` must name the one on the head, as in `signals.gyro: '^gyroscope_1_[xyz]$'`.

:::{important}
The IMU match holds only when the participant turns the head during the video and the face or the body points are found for much of it. For a participant who sits still, the correlation has no clear peak and the file is flagged with low confidence. The start times written by the two devices are shown as a hint but never applied, since they are set by hand and record only whole seconds.
:::

An offset from marked events is as accurate as the marks are placed on the video, usually within a few frames; one from the IMU is accurate to about a tenth of a second. Either is ample for haemodynamic signals that follow behaviour by several seconds, but not for signals such as EEG, which need a shared trigger recorded by both devices.

**Coherence between participants.** The coherence maps nirspipe saves lie on the clock it shared between the members, which starts a known number of seconds into each member's recording. MACAW finds a member's SNIRF file in the signals table by its BIDS subject label and places the series on that file's clock, so it moves with that file's offset, including one set by hand later. Where the other member's file is placed too, the two must agree to within 0.3 s, or the series is flagged. The series waits while the file it follows does, and while the two members disagree; **Keep** then accepts the disagreement as it stands, until an offset of either member changes it.

A file placed in neither way, or one flagged, waits for a person at the check *Where each signal file sits* (`signals.review`). By default every offset found waits until a person has looked at it; with `flagged` only those in doubt wait, and with `skip` none.

## The Signals page

The Signals page shows the recording's video with a strip beneath it. Each file is drawn as a montage, as fNIRS acquisition software draws it: one row per source-detector pair, with HbO in red and HbR in blue in the same row, or the two wavelengths in two colours for raw intensities and optical density. Each participant's files are drawn one stage at a time: the stage listed last for them in `signals.csv`, usually the processed series, unless *Stage* picks another, such as the raw intensities to see a movement or to check where a file sits; a participant without the stage picked keeps their last listed. The events and the IMU lane come from every stage whichever is drawn. The first ten pairs of each file are shown; *Channels* picks others. The rows of a file share one scale, which − and + beside the file's name make smaller or larger. The slider beside them draws the rows through a zero-phase low-pass filter at 0.5, 0.2 or 0.1 Hz, which takes off the heartbeat; it changes the drawing only, not the files, their placement or the export, and the browser remembers it. Each row is drawn as its change from its own mean over the video; raw intensities, whose level differs many times over between channels, are drawn as the percentage change from that mean. A table's channels each take a row scaled to its own range, since their units differ. The events a file marked are drawn as dashed lines through its rows and in a lane of their own, where its offset puts them, so a misplaced file shows as events that fall beside what happens in the video. A movement of the participant appears as a jump in many rows at once. Measures from the video and codes can be added as lanes of their own. For a coherence series, a lane draws the band-mean coherence of all channel pairs on a scale from 0 to 1, and *Coherence pairs* adds chosen pairs beside it. For each participant with an IMU, a lane draws the turning speed of the head on the video and that of the gyroscope together; where the file is placed correctly, their peaks coincide.

Under *Where each file sits*, each row is one clock: a participant's SNIRF files, a table, a BIDS recording, or the streams of one XDF file. **Keep** accepts the offset that was found, and typing another offset sets it by hand for every file on the row. A kept offset is shown again when a later run, for instance after more events were marked, places the file differently: more than 0.3 s away, along a line where it was not (or the reverse), or with a doubt it did not have. Without marked events or an IMU, the offset is found by eye: a movement of the child shows as a jump in many rows of the raw file at once, and the offset is changed until the jump falls on the movement in the video.

The marks lane holds stretches and moments that a person marks while watching, such as a child touching the cap. Dragging on an empty part of the lane marks a stretch, and pressing M marks the moment at which the player stands; a new mark takes the name of the last one, and each may carry a note. Each mark is stored with the name entered under *Your name* at the top of the workbench, and the lane accepts none until a name is entered. Marks are saved in `marks.csv` on the recording's clock, and the Segments page shows and edits the same marks ({ref}`marks`). Unlike segments, they do not change any measure, except those whose name `segment.cut_marks` lists, which are cut out of the recording ({ref}`cut-out`).

:::{important}
The coherence at a moment is the mean over the frequency band of the analysis, so each value spreads over the periods of that band, tens of seconds at 0.02 to 0.1 Hz, and blood oxygen follows behaviour by several seconds more. The lane shows which minutes are more coherent than others; it cannot be read against single moments of the video.
:::

## Exporting

{bdg-success}`What you get`

`macaw export -f signals`
: One table per signal file, with a row for each of the file's own samples: its time on the file's clock, its time on the recording's clock, every channel, and every frame-level measure of every participant averaged over the video frames nearest that sample. A data dictionary beside each table gives the offset that was used. The measures are empty before and after the video.

`macaw export -f nirspipe`
: An events table for each run, with onsets counted from the file's first sample, as nirspipe and BIDS count them, which nirspipe reads with `--events-path`, and a table of stretches to leave out, which it reads with `--bad-spans`. The command prints both options. Which codes, marks and segments become events is set in `signals.events`; a coding tier gives one event per code, named after the participant's role where the code belongs to one (such as `child.question`), and a tier coded by several people is named as `tier/coder`. Since nirspipe takes the events of one name as one condition, two tiers, marks or segments that would give events of the same name stop the export, to be renamed. The marks listed in `signals.bad_marks` become the stretches to leave out; a mark of a moment has no length to leave out and is skipped, which the export says. Only SNIRF files enter this export; XDF streams, tables and coherence series are not what nirspipe reads.

While any file's offset waits for a person, neither export writes anything, and both name the files to look at first. Events lasting a few seconds suit the general linear model; for wavelet coherence, a condition has to last long enough to contain several cycles of the frequency of interest, roughly half a minute or more at 0.1 Hz, so segments of the interaction are the more suitable unit there.
