# Using MACAW

This page describes the standard procedure, from organising the recordings to exporting the data set. Optional analyses are described in the chapters that follow: {doc}`coding`, {doc}`review_aids`, {doc}`measures`, {doc}`three_d`, {doc}`signals`, and {doc}`projects`.

## Before you start

### Requirements

- Audio or video recordings of the interaction, or both. A separate microphone per participant is preferable; a single camera with its built-in microphone is also supported.
- A computer with an NVIDIA graphics card for more than a handful of recordings; the default transcription uses about 10 GB of its memory. Without one, every step still runs, but considerably more slowly.
- Free disk space roughly equal to the size of the videos, since MACAW stores one normalised copy of each video.

### Scope

- The original recordings are never modified. All output is written to a separate project folder.
- Transcription supports many languages. Lexical and syntactic measures are currently available for English only.
- Dyadic recordings are the most thoroughly tested case. Groups of three or more participants are supported.
- MACAW describes each recording. It does not perform statistical inference or compare groups; the analysis remains with the researcher, whose own indices, such as synchrony between two participants, it can compute for every recording ({ref}`analysis`).
- Where a decision cannot be made reliably by software, MACAW pauses and asks the researcher rather than guessing.

### Installation

MACAW is installed once per computer, usually by whoever maintains it.

1. Install Python 3.11 or 3.12, git and ffmpeg.
2. Install PyTorch 2.8 or later for the computer's graphics card, following the instructions at [pytorch.org](https://pytorch.org/get-started/locally/). Installing it first ensures that the graphics card is used: step 3 would otherwise install a release from the general package index, which on Windows runs on the processor only.
3. Install MACAW with all its components:

   ```bash
   pip install "pymacaw[audio,asr,text,vision,gui,report] @ git+https://github.com/AU-CONNECT-Lab/Multimodal-Automated-Coding-and-Analysis-Workbench.git"
   ```

Three tools are not bundled because of their licences: YOLO (body pose), OpenFace (face) and openSMILE (standard acoustic feature sets). They need to be installed only if they are selected in the settings. The models for speech (Qwen3-ASR for transcription, Nemotron 3 Diarization for separating voices on a shared microphone) are fetched from Hugging Face on first use. Two alternatives need their terms accepted once on the Hugging Face website and a Hugging Face login on the computer: pyannote for separating voices, and SAM 3, which follows objects in the video by default; where SAM 3 cannot be had, objects are followed with open models instead and the run says so ({ref}`objects`). The speech recogniser WhisperX (*Transcription*: `whisperx`) can still be chosen, but it needs a Python environment of its own, installed with `pymacaw[audio,whisperx,text,vision,gui,report]` after the PyTorch release WhisperX requires, because it holds back the libraries the default models need; in that environment voices are separated with pyannote, and objects are followed with the open models.

Once MACAW is installed, the *This computer* panel on its settings page reports whether ffmpeg and the optional programs are found.

## 1. Organise the recordings

{bdg-warning}`You do this`

Create one folder per recording. Inside it, create one folder per recording device (each camera and each microphone or sound recorder) and place that device's file in it. The device folders carry the same names in every recording; the names are chosen freely and are described once in {ref}`step 3 <setup>`. The names of the files themselves play no part, so files as a camera writes them, such as `00001.MTS`, need not be renamed.

```text
recordings/
  dyad01/
    front/
      00001.MTS           camera facing the child
    side/
      00001.MTS           camera filming both participants
    parent_mic/
      take1.wav           microphone worn by the parent
  dyad02/
    ...
```

Each device folder holds exactly one file, apart from the eye tracker's export beside the video of a camera worn on the head ({ref}`eyes`). A recording in which a device folder holds two files is not processed until one of them is removed; a recording that lacks a device, or holds a folder or file outside the device folders, is processed with a note in the quality-control report. Video is read from `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, `.m4v`, `.mts`, `.m2ts`, `.ts`, `.mpg`, `.mpeg` and `.wmv` files, sound from `.wav`, `.flac`, `.mp3`, `.m4a`, `.aac`, `.ogg` and `.opus` files. A file of another kind in a device folder is not read; the run plan (`macaw run --dry-run`) and the quality-control report name it. Such a file can be converted with ffmpeg first, for example `ffmpeg -i clip.vob -c copy clip.mpg`.

Single camera
: The sound is taken from the camera and the voices are separated automatically. In the setup, the camera is said to carry the voices of all participants, and *Microphones* is set to `shared` (one shared microphone) in the settings. Each voice is then assigned to a participant in step 6.

Several sessions per participant
: Use one folder per family or participant with one subfolder per session, for example `sub-01/ses-1`, and describe this layout once under *Recording folder pattern* in the settings, here `sub-{group_id}/ses-{session_id}`. Several tasks per session are described in the same way, for example `sub-{group_id}/ses-{session_id}/task-{task}_run-{run}`.

Excluding a recording
: A recording can be excluded without moving any files, by adding `excluded_recordings: [dyad07]` under `project:` in the *project.yaml* box of the settings page.

## 2. Create a project and open the workbench

{bdg-warning}`You do this`

This is the only step that requires the command line. In a terminal, run the following three commands, substituting the project name and the folder that holds the recordings:

```bash
macaw init parent-child-play --name "Parent-child play" --raw-dir "D:/recordings" --roles parent,child
cd parent-child-play
macaw gui
```

The first command creates a project folder containing a settings file (`project.yaml`) and a results folder. `--roles` names the people in each recording, one name per person; without it they are `subject_1` and `subject_2`. Roles are best settled before the first run, since cameras and voices are named by them. The last command opens the workbench. In later sessions the last two commands suffice. `macaw gui --browser` opens the workbench in a browser tab instead of a separate window. Most steps can also be taken from the command line; the {doc}`commands` lists the commands with their options.

The workbench has seven pages and a settings page behind the gear icon. **Open folder** opens the project folder on the computer. A warning or a failure from a button stays in view at the bottom of the window, clear of the small player window on the Review page, until the next action on that page replaces it or its close button puts it away.

```{figure} screens/overview.png
:width: 100%
:alt: The Overview page: four tiles with the number of recordings, the share of work up to date, the failed tasks and what waits for the researcher, a drawing of the workflow, and a grid with a square for each recording and step.

The Overview page of a project with six recordings. One recording failed at the first step, one waits for the researcher to check an offset, and one has a changed input file.
```

Overview
: The page the workbench opens on. Four tiles give the number of recordings with the participants and the task time, the share of work up to date, the tasks that failed last time (opening the Run page) and what waits for the researcher, checks and coded units (opening the Review page). An unsaved setup is named above them, since nothing runs before it is saved. The workflow draws each step where it comes in the run, in a lane by what it works on (preparation, speech, voice, body, face, gaze, coding); its dot takes the colour of its most pressing state across the recordings, and a number gives how many recordings failed or wait there. Pointing at a step lights up the steps it needs; clicking it opens it on the Run page, or a check on the Review page. The grid below shows the status of every step for every recording: a row per step, in the same lanes and order as the workflow, and a column per recording. The recordings that have something to do come first; those with everything done are folded behind a line under the grid, which opens them at its right end. Where the columns are more than the page holds, the grid scrolls sideways and the step names stay in place. A row ends with how many recordings failed, wait for a person or are left to run at that step. Clicking a square opens the step's results when it is up to date, the recording's reviews when it waits for one, and otherwise the Run page with that recording and step selected. Pointing at a square shows, in a bubble beside it and again beside the grid, the recording with what is left for it, the step's full name and its state, under a key that counts the squares of each colour. Each check by a person ({ref}`step 6 <review>`) has a round square of its own among the steps: green when a person decided it, light green when it was left to the software, orange while it waits, and grey when there was nothing to check or the run has not reached it. Steps are named in plain words, in short at the head of each row; pointing at a name shows its full name, as the workflow gives it, and the step's own name, which the commands use.

Setup
: The cameras and microphones of the recordings: what each device folder holds, whom each camera is used for, whose voices each device carries, where everyone and everything is in the room, and who is who on each camera ({ref}`step 3 <setup>`). Projects with several cameras filming the same participants also calibrate them here for three-dimensional measures ({ref}`three-d`).

Run
: Selecting recordings and steps, starting a run and following its progress.

Review
: Decisions that await the researcher. The number on the tab gives their count.

Agreement
: Agreement between coders, people and machine, on one tier across the recordings ({ref}`own-coding`).

Segments
: Naming parts of a recording, such as a free-play and a clean-up phase, within which every measure is computed again ({ref}`segments`), and setting the part of a recording that is analysed.

Results
: The quality-control report and every measure plotted over time.

Settings (gear icon)
: All settings of the project. Under *Only for you*, the workbench's style (Lab, Playroom or Blueprint) and light or dark mode are chosen for the current browser only.

Processing steps appear under short names, for example `text.asr` for transcription and `pose.kinematics` for movement measures.

(setup)=
## 3. Describe the setup

{bdg-warning}`You do this`

Before anything can run, the participants, cameras and microphones are described on the Setup page. Nothing is inferred from the names of folders or files: the description entered here is the only record of which file belongs to whom.

The card *The setup* lists the participants, cameras, microphones and things on the left, shows the room in three dimensions in the middle and the settings of the entry chosen on the right, with a top, a front and a side view below. Choose an entry in the list, or click it in any view, to see and change its settings.

```{figure} screens/setup.png
:width: 100%
:alt: The setup card: a list of the participants, cameras and things on the left, a room in three dimensions with a parent, a child, a table and two cameras whose fields of view are drawn, and a top, a front and a side view below.

The card *The setup*, with two participants at a table and two cameras, each with its field of view.
```

People
: The participants, by role. **Add** with *Person* adds a role to the project, so that every recording has that participant; a role is renamed or removed under *Project* in the settings.

Cameras
: Each camera carries the name of its folder in every recording. A grid states, for each participant, whether the camera is used for their body (pose and movement), their face (facial action units, head orientation, blinks) and their gaze, and whether the camera's own microphone carries their voice. A camera used for a single participant is that participant's own camera. A camera whose sound is not to be used, for example because every participant wears a microphone, carries no voice. The last column, *Wears it*, marks the camera of eye-tracking glasses as worn on one participant's head ({ref}`eyes`).

Microphones
: Each microphone or sound recorder carries the name of its folder and states whose voices it carries. A device that carries one participant's voice alone serves as that participant's own microphone; the voices on a device that carries several participants are separated automatically and assigned to participants by the researcher (step 6). Another participant's voice still leaks into an own microphone, more quietly, so the voice measures taken from it (pitch, intensity, voice quality and the standard feature sets) rest only on the stretches of the owner's transcribed words, with words less than 0.5 s apart joined; they therefore need the transcript, and a participant none of whose words was recognised has none.

Things
: Objects of interest, such as a table or a toy, which serve as targets of gaze ({ref}`gaze`) and appear in the drawings.

**Add** adds a camera, microphone, thing or participant, and *Remove this camera* (or microphone, or thing) takes it out of the setup. **Save the setup** checks the whole description and writes it to the file `setups/main.yaml` in the project folder; until then the card shows *unsaved changes*. The table *What each recording holds* then lists, for every recording, the file found in each device folder, together with any device that is missing and any folder or file that was not read. This table should be checked before the first run.

When the devices differed between sessions, for example after a change of camera, a second setup is started under *New setup*, and each recording made with it names it in its own settings file in the `recordings` folder of the project (here for `dyad07`, in `recordings/dyad07.yaml`):

```yaml
setup:
  name: home_visits
```

(room)=
### The room

Where the participants, devices and things are is optional, and a project runs without it. It is used to infer whom a participant looks at from their head direction ({ref}`gaze`), it yields notes on what each camera sees, and it provides a drawing of the arrangement for a publication.

Positions are given seen from above, across and along the room from a corner chosen as zero, with heights from the floor, in the project's unit of length: centimetres by default, metres or inches when chosen as *Length unit* under *Project* in the settings. Changing the unit there converts the lengths already entered. Each participant has a position, an eye height and the direction they face; each camera a position, the height of its lens, the direction it faces, how far it is tilted down and the angle its picture spans across (often given in the camera's specifications, otherwise found as described below); each microphone a position and a height; each thing a position, a height and, for drawing, a width and a depth. Directions are given in degrees clockwise from straight along the room as seen from above. The room's width and length, entered first in the *Room* row at the top of the list, draw its walls. A value left blank is drawn faintly at a typical height and is not used by the analysis.

An entry not yet in the room, such as one just added, is placed by clicking where it stands in the plan, the three-dimensional view or the top view, or by dragging it from the list into one of these; *Put in the middle* places it in the middle of the room. *Plan*, above the large view, shows the room from above as in the drawing for a paper, and is shown first while nothing is placed.

Values can be typed in the settings of the chosen entry or set by dragging. In the three-dimensional view and the top view, an entry is dragged across the floor; in the front and side views, it is dragged across and up or down. When an entry is chosen, the ring around it turns it, the knob in front of a camera tilts it, and the arrow above it changes its height. The R key turns the chosen entry by 15°, and Delete takes it out of the room while keeping its other settings. Dragging the empty floor turns the three-dimensional view, the scroll wheel zooms any view, and **Fit** shows the whole room again. The flat views are drawn either in the style of the drawing for a paper (*Drawing*) or as views of the three-dimensional model (*Model*). A camera or microphone used for one participant alone is shown in that participant's colour. When the arrangement differed in some sessions, those recordings can change parts of it in their own settings files.

When a camera is chosen, *What it sees* lists each participant it is used for, with their distance from it, the angle at which it sees their face (a face seen from more than 90° is seen from behind) and whether they fall inside its picture. When it is used for the body of two participants or more, a line states how much more length a pixel represents at the farther one than at the nearer; a single pixel scale then misstates one of them ({ref}`scale`). A camera that leaves someone outside its picture or sees a face from behind is marked in the list.

*From a camera*, above the three-dimensional view, shows the room from where a chosen camera stands, with its direction, tilt and picture angle, half transparent over a frame of that camera's file from a chosen recording and moment. Drag in the view to turn and tilt the camera, and scroll to change its picture angle, until the drawing lies on the picture; the camera's settings change accordingly.

With several calibrated cameras, **From the calibration** fills in each camera's position, height, direction, tilt and picture angle from the calibration, tied to the room by the values already entered and by the board lying flat in the calibration clips ({ref}`three-d`). The values entered by hand are kept with the setup as measured, and a later placing is checked against them rather than against the previous placing; each value given, where the calibration puts it and by how much it is off are written beside the setup file as *<setup>_placing.csv*.

**Draw for a paper**, or `macaw draw-room`, writes a top view and a side view of the saved arrangement at 300 dpi as `setups/main.png`, with the participants, the cameras and what each sees, the microphones, the things and a scale bar, and no further annotation.

## 4. Configure the project

{bdg-warning}`You do this`

The settings most studies adjust are arranged as a form in six groups. All other settings can be edited as text in the *project.yaml* box below the form; a setting the file leaves out takes its default, and `macaw config show` lists every setting with the value in effect. On saving, MACAW validates the settings and lists the finished results that the change would make out of date.

```{figure} screens/settings.png
:width: 100%
:alt: The settings page: links to its groups, the Project group as a form with a short note under each field, and on the right the choices kept in the browser and the programs found on the computer.

The settings page. The links at the top lead to each group of settings.
```

Project
: Location of the recordings, the number of participants per recording and their roles. *Task starts at* and *Task ends at*, in seconds, restrict the analysis to the task period, for example to exclude the experimenter's instructions.

Video
: Whether videos are converted to one format and frame rate before analysis, and at what quality.

Steps
: Which measures a run produces, and how many recordings are processed in parallel.

Tools
: The program used for each kind of measurement, the spoken language, and whether each participant has a microphone or the participants share one. **Body pose has no default**: select MediaPipe, YOLO or ViTPose explicitly (see {ref}`privacy`). ViTPose runs offline under an open licence (Apache-2.0) and finds the 17 body points of the other two; it is slower than YOLO, which needs a separate installation and is licensed under the AGPL.

Checks by a person
: For each check described in {ref}`step 6 <review>`, whether MACAW always waits for the researcher, waits only when uncertain, or never waits.

Coding
: The codebook and the language model, needed only for {ref}`language-model coding <coding>`.

:::{tip}
When the task starts or ends at a different time in each recording, give each recording its own times in a file named after it, such as `dyad01.yaml`, in the `recordings` folder of the project. Dragging the ends of the analysed part on the Segments page writes this file. Such a file can override other settings for that recording as well.

```yaml
segment:
  task_start_s: 42
  task_end_s: 402
```

When every recording should be cut to the same length counted back from its end, set *Keep only the last (s)* instead of the start, `segment: {keep_last_s: 300}` in *project.yaml*. The part kept ends at *Task ends at* when that is set, otherwise where the recording ends. A recording shorter than that is analysed whole, with a warning in its quality report, and the Methods text says how many there were.
:::

:::{important}
Backchannels (short responses such as "mm-hm") are coded only when the words that count as backchannels are listed, because these depend on the language spoken. An utterance is coded as a backchannel when it consists only of listed words, is short, and does not take the floor. Add the list in the *project.yaml* box:

```yaml
coding:
  backchannel_lexicon: [mhm, mm, uh-huh, yeah, okay, right]
```
:::

## 5. Run the analysis

{bdg-primary}`MACAW does this`

On the Run page, select the recordings and the steps, then press **Run**. Steps that a selected step depends on are included automatically. The **Run** button at the end of a step's row runs that step alone, with its prerequisites, for the selected recordings. **Preview** lists what would run without running it, and **Stop** ends a run cleanly. Processing a single recording first is a quick way to confirm that the setup works.

Before any step starts, a run checks that every step it has to run can run on this computer with the settings of each recording: that its program is installed, that a setting without a default (such as the pose backend) is filled in, and that every voice can be read, which a shared microphone or a camera's own sound allows only when the voices are separated (*Microphones* set to `pyannote`). If anything is missing, nothing is started, and the output lists each reason; **Preview** reports the same.

Several recordings are processed at once (*Recordings at once* on the Settings page, `macaw run -j`). Of these, the steps that use a graphics card, such as transcription and the body, face and gaze steps, run one per card, each on a card of its own, because two of them on one card compete for its memory and both slow down. *Of those, on a graphics card* (`execution.gpu_workers`) sets another number, for example 2 on a card with a large memory. The cards used are those named in the environment variable `CUDA_VISIBLE_DEVICES`, or every NVIDIA card of the computer when it is not set; **Preview** states how many such steps run at once and on which cards. On a computer without an NVIDIA card these steps run on the processor and are not held back.

```{figure} screens/run.png
:width: 100%
:alt: The Run page: the recordings as ticked chips, and the steps in the order they run, each with the count of its tasks in every state and a Run button of its own.

The Run page. Each step shows how many of its tasks are in each state.
```

The status of each step is shown as follows:

| Status | Meaning |
|---|---|
| {bdg-success}`up to date` | Completed with the current settings. It is not run again. |
| {bdg-info}`not run yet` | Runs the next time **Run** is pressed. |
| {bdg-warning}`to run again` | A setting or an input file it depends on has changed since it ran, or the model or program behind it: another backend, another installed version of it, or an edit to a backend of the project's own. Results made in another environment are therefore run again in this one. |
| {bdg-warning}`waiting for a person` | Paused at a check. See {ref}`step 6 <review>`. |
| {bdg-danger}`failed last time` | The output at the bottom of the page gives the reason. |

The window may be closed at any time. The next run resumes where the previous one stopped and does not repeat completed work.

(review)=
## 6. Review automatic decisions

{bdg-warning}`You do this`

Some decisions cannot be made reliably by software. When MACAW reaches one, processing of that recording pauses at that point while the other recordings continue. The Review page lists what is waiting; select a recording to see its items. The recording is chosen at the top of the workbench, beside the project's name, and stays chosen on the Setup, Review, Segments and Results pages, the pages that show one recording; a square clicked on the Overview chooses its recording too. The list gives, after each name, how many items wait on it and the tags of its notes, and the arrows on either side of it move to the recording before or after. Enter a name under *Your name* at the top of the workbench, beside the recording, first: each decision is stored with it, and the browser keeps it for later sessions. Until a name is entered, the page saves nothing: everything on it but the player is greyed out, and a notice at the bottom of the window says so. The Review, Segments and Signals pages all read this one name.

The *Play* card at the top of the page plays one camera, with its own sound or, for a camera without sound, with the sound of the device that hears the most participants, placed by the offsets between the files. A run makes this small copy for each camera of each recording it runs, and again when the files or offsets change; before that, it is made with **Make a copy to play here**, or for every recording at once in the background with **Make copies of every recording** (`macaw previews`). Below the player, a time strip holds the play button, speed, sound and zoom; the time beside the play button can be typed (as `1:43` or `103`), and the ruler can be clicked or dragged. Holding Ctrl while scrolling over the strip zooms in on a long recording, and Shift with the scroll wheel moves along it. The strip marks the analysed part of the recording and, under *On this page*, each moment the page lists, such as a review frame, a doubtful line or a speech act; clicking a mark plays from there. Once the page scrolls past the card, the video and its strip stay in view in a small window at the bottom right, which its title bar drags anywhere in the page and which opens where it was last left; every time shown on the page in the same colour as a link plays the camera from that moment. On the *Who is who* and *Frames* tabs the player is also where people and objects are clicked on: once paused, it shows that moment's frame from the camera's own file, sharper than the copy that plays, with what the open tab's check draws on it, and that check's names, fields and buttons stand in a row under the time strip. On *Frames*, a choice above that row switches between where the objects start, measuring a length and who looks where. A time clicked in one of these cards stops the player there instead of playing on, with its card's check on the player. Playing hides the frame again, and the small window at the bottom right only plays. Without a copy, the strip still chooses the moment, and a time clicked further down the page brings the card back into view with its button to make the copy.

Under the player, the cards are in tabs: *Who is who* (who is on camera, the voices on a shared microphone, who speaks each line), *Offsets* (the offsets between files), *Frames* (what a model saw on the review frames, pixels to centimetres, where people look, the things followed), *Coding* (the researcher's own coding, speech acts, the transcript) and *Notes*. A tab appears only when the recording has something in it. Each tab gives how many items wait in it, checks and coded units, and lists the checks that wait at its top, in plain words, or with the command that moves it on where no button on the page does, as before the files are aligned or after a file is added to them; a check that a project adds itself waits under *Notes*. The page opens on the first tab with something waiting, and a check's square on the Overview opens the tab that holds it. The tab chosen stays open when the page is drawn again after a save or with **Refresh**, the bar of tabs stays under the page's tabs while the page scrolls, and the strip marks only the moments listed in the open tab.

```{figure} screens/review.png
:width: 100%
:alt: The Review page for one recording, scrolled down so that the player and its time strip sit in a small window at the bottom right, under the tabs of the page's cards with Offsets open: the check that waits, and the offset between its two cameras with the confidence, a Keep button and the figure to inspect.

The Review page of a recording whose two cameras could not be aligned with confidence.
```

### Offsets between files

{bdg-secondary-line}`only when uncertain`

Separate devices start recording at different moments, and MACAW aligns them by their sound. Inspect the figure for the file and play the clip, then keep the estimated offset, or set one by hand with `macaw set-offset`, which the card names; the offset is positive for a file that started after the reference. Offsets are best settled before anything is marked on the recording: segments, gaze labels and imported coding keep the recording time they were given, so a later offset moves the files under them, and `macaw set-offset` names those already there.

The clip shows ten seconds from the start, the middle and the end of the recording, with every camera side by side, a waveform for each sound and all the sound mixed together. A file that is out of step sounds doubled or echoed, and the peaks of its waveform fall beside those of the others. For a camera without sound the clip is the only check: compare a clap or the movement of the lips with what is heard. The clip is made again whenever an offset is set by hand.

A device whose clock runs at a slightly different rate also drifts away from the others over a long recording. When the offset of successive segments moves along a straight line by more than 20 ms across the recording, MACAW corrects the drift along that line, resampling the file's sound and rescaling its frame times, and holds the file here; the figure shows the segment offsets and the line. An offset entered by hand is applied as it is, without drift correction.

(naming)=
### Who is on camera

{bdg-secondary-line}`only when uncertain`

Which person in a picture is which participant is stated by the researcher, once per camera and recording, on the paused player, with the *Who is who* tab open. Play the camera, and pause at a moment at which the participants the camera is used for are all in view and clearly apart; the player then shows that frame. Choose a participant among the names under the time strip, each shown in a colour of their own, and click on them; choose the next and click again. A click on a participant's face or chest is the safest. Once the people have been detected (`pose.detect`), they are drawn on the frame in grey, and a click colours the person it falls on, or says that it falls on no one or on two people at once; a person then appears in the participant's colour exactly as MACAW will read the click. Press **Save the names**. MACAW names whoever was detected under each click and follows them through the rest of the recording. The frame first shown lies a fifth of the way into the analysed part of the recording, whose ends are marked on the time strip; a moment outside it is flagged, because only the analysed part is read for people and a click there names no one. The clicks saved for the camera are listed in the *Who is on camera* card with who made them, those outside the analysed part marked as unused. A click at a further moment is added to the earlier ones rather than replacing them, so a click that is no longer wanted is removed with **Take back** on its row; **Clear this camera's names** removes them all. When the analysed part is moved after clicking (a later task start, for example), the clicks that now fall outside it are left out of the run with a note in the quality report, and the camera waits only if a participant has no click inside it.

A camera used for one participant alone needs no click as long as no one else is ever in view on it at the same time. Every other camera needs one, and its recording waits here until it has one. A camera also waits when a click fell on no one or on two overlapping people, when two names were clicked on one person, or when someone who was not named is in view nearly as long as the participants who were; the card states the reason and the times at which to look. When the tracker loses a participant and finds someone again at about the same place and size, it takes that person to be the same participant; after more than `pose.rejoin_review_s` (10 s by default) unseen, the camera waits here with the time of the return, because someone else may have taken the place. When the tracker loses a participant for a while and finds them elsewhere, a further click at a moment after their return names them again. Press **Draw review frames** to see each person's box with the name it carries, and run again after clicking. **Keep as it stands** accepts the naming as it is, doubts included; the acceptance is recorded with who made it, together with where each participant's box was in every frame. When pose runs again, for instance after a stretch is cut out or a pose setting is changed, the tracker usually numbers the people anew; whether it does or not, the acceptance stands as long as the same participants are named, no new kind of doubt appears, and, over the frames analysed now, each participant's box is where it was in all but 5% of the frames or all but a second (`pose.names_overlap`, 0.95 by default), with no more than 5% of their boxes now given to someone else; otherwise the camera waits again. Frames no longer analysed, such as a stretch now cut out, are not compared. Frames analysed now but not when the naming was accepted, such as a stretch no longer cut out, count as frames where the box differs, since nobody looked at them; a stretch moved by up to a second therefore leaves the acceptance standing. A participant's box counts as where it was only where it overlaps their own earlier box at least as much as anyone else's, so a child sitting on a parent's lap is not taken for the two names changing places there, and the names changing places is not taken for a lap. The quality report states each acceptance carried over in this way and how closely the boxes agreed, and, where an acceptance no longer stands, why; the Review page shows the reason on the camera's card. Suggestions in place of clicks are available as an option ({ref}`suggest-names`).

From the command line, the same is done with `macaw name-people -r dyad01 --camera front --at 12.5 --person parent=0.3,0.5 --person child=0.7,0.6`, where each position is given as a share of the picture's width and height, measured from its top left corner; `macaw name-people -r dyad01 --camera front --remove --at 12.5 --person child` takes back that click, and without `--person` every click at that moment.

A mirror, a window or a doorway in the background may show a person in every recording, who is then tracked for as long as the participants and keeps each recording waiting. Such a part of the picture is marked once per camera: choose **area to ignore** among the names under the time strip, click two opposite corners of it on the paused player, and press **Ignore this area**. The area is kept with the setup and therefore applies to every recording filmed with it; from the command line, `macaw ignore-area --camera front --area 0.75,0,1,0.5` gives its left, top, right and bottom edges as shares of the picture, the command with the camera alone lists the areas, and `--remove 1` takes one back. Marking an area repeats only the naming of people (`pose.keypoints`), not their detection. A body is left out when the middle of it lies inside an area in more than half of the frames in which it was tracked; it is neither named nor counted as someone unnamed, and its keypoints remain in the output without a name. A participant who sits in front of the area for most of a recording would be left out in the same way, so the area should cover the mirror and as little else as possible. The quality report draws, for each camera, where every tracked body was through the recording, with the areas hatched, and lists the tracks left out and for how long they were in view, so that this can be checked for each recording.

A keypoint the pose model is not sure of is left out: by default each point below a confidence of 0.3 (`pose.min_confidence`), and every point outside the picture. The points of young children often come with less confidence than those of adults, so a role can be given a value of its own, applied to each participant of that role once they have been named; people are always named with the common value:

```yaml
pose:
  min_confidence_by_role: {child: 0.2}
```

Both values are applied when the detections are read, so changing them repeats only the naming of people (`pose.keypoints`) and the steps that follow, not the detection. Points kept at a lower confidence are less reliable, which the review frames of the quality-control report show. Each pose backend scores its points in its own way (ViTPose, for instance, gives the peak of a heat map rather than a probability that the point is visible), so after changing `pose.backend` the share of missing points in the quality-control report is worth a look before keeping the same values.

### Voices on the shared microphone

{bdg-secondary-line}`always`

MACAW separates the voices, by default with Nemotron 3 Diarization (*Telling voices apart*: `nemotron`), which counts the voices itself and of which as many are kept as there are participants, those that spoke longest; `pyannote` is the alternative. Where the transformers library installed has no Nemotron, as in an environment with whisperx, pyannote is used instead, and the run and the quality report say so. Read what each voice says, listen to its clips, and assign it to a participant. A voice that belongs to none of the participants, such as an experimenter's, is assigned *none*. MACAW proposes a participant for each voice from the participants' own microphones, their faces and, where set, what each voice says and how high it is ({ref}`voice-hints`), and fills in the proposal; a weak one is marked to be listened to. From the faces, MACAW reads how much each face is the one speaking at each moment (`face.speaking`), with a model that judges whether the movement of the lips goes with the sound (Light-ASD, trained on AVA-ActiveSpeaker), and the mouth movement (`face.movement`), which is used where the first is missing. Both are read by themselves whenever the run reads the faces (`face.au`) and the voices share a microphone; `face.speaking` runs on the graphics card and fetches its model weights (4 MB) on first use. Its model learnt from adults speaking in films; how well it reads young children's faces has not been measured, so the suggestions for a child are to be checked by listening. By default every shared microphone waits for the researcher to confirm or change the proposal and press **Save these names**; play a clip on the video to see whose mouth moves. With *Voices on a shared microphone* set to wait only when uncertain, MACAW keeps a proposal it is sure of by itself and waits only when it is uncertain, that is, when any voice in it is marked to be listened to; the Overview then shows that check as left to the software. Names are kept with the separation they were given on. When the voices are separated again, as after a change of graphics card, computer or library version, the separation can differ by a few hundredths of a second; the names stand when each earlier voice and one voice of the new separation speak together for at least 95% of the time either of them speaks (*Names after separating again*, `text.voice_names_overlap`), leaving out a quarter of a second around each start and end of their turns, where the two separations may differ by such small amounts, and any stretch cut out of the recording ({ref}`cut-out`), follow their voice where it now has another label, and the quality report says so with the share. Where the voices differ more, for instance after the analysed part changed, a label may now be another participant, so the recording waits for the voices to be named again, and a proposal is not kept by itself over names a researcher gave. The same holds for the lines given to another speaker and for *Nobody else speaks*. Set the share to 1 to have the voices named again whenever the separation changes at all.

Someone besides the participants
: When no other voices are expected, MACAW also looks once for one voice more than there are participants. Where it finds at least 5 s of speech in one, for instance an experimenter giving instructions in a video that was not trimmed, the recording waits and the card states where that speech lies, with clips to listen to. **Cut that part out** marks each stretch in which that voice speaks to be cut out of the analysis ({ref}`cut-out`) and opens the Segments page, where the marks can be checked and adjusted; the recording is then processed again from the start, with the voices still told apart on its whole sound; the names given carry over where the voices found agree with those named, and the card asks again where they do not. **Keep it as a voice of its own** sets *Other voices on a shared microphone* to 1 for this recording alone; its voices are separated again on the next run and the further one is assigned *none*. **Nobody else speaks** records that the researcher listened and heard only the participants (`macaw accept-voices -r dyad01 --nobody-else`). The check is a prompt to listen, not a finding: it can report a further voice where there is none, usually a part of one participant's speech, and it can miss a person who speaks only for a few seconds.

Two participants within one voice
: Participants whose voices are alike may be separated poorly, so that one voice holds lines of both. Once the voices are named, the card states for how many lines the faces speak against the voice they fell in, where faces were read. When the clips, the lines or that count show a mixed voice, tick **One voice holds two people here** before saving the names. The recording then waits at a second card, *Who speaks each line*, which lists every line with the participant whose voice it fell in and a speaker to pick. Lines that the faces speak against come first. Such a line is marked *sure* when the suggested speaker's face scores as speaking and the other's as not, by at least 1 between them, or, where only the face of the participant whose voice holds the line was read, when that face scores below -1 over a line of at least 1 s; other lines the faces speak against are marked *doubt* and are meant to be listened to. Where `face.speaking` did not run, mouth movement is used instead, and a line is *sure* only when both participants' mouths were read during it, it lasts at least 2 s, and the suggested speaker's mouth moved while the other's was still. Neither points to every misplaced line, and mouth movement to only some, mostly the longer ones, so the lines left unmarked are to be listened to as well. **Give the sure ones to the person suggested** changes those lines without listening and leaves all others as they are; **Save these speakers** keeps the speakers picked by hand; the two can be combined. Where one line holds both participants, play the video, pause where the second one starts, pick that speaker and press **Split there**. A changed line counts as its new speaker's in the transcript, the turn-taking measures and the voice measures, and the quality report and the Methods text state how many lines were changed and how many of them without listening. Without the tick no line is changed. From the command line, `macaw accept-voices -r dyad01 --rename SPEAKER_00=parent,SPEAKER_01=child --mixed` marks the voices as mixed, `macaw line-speakers -r dyad01` lists the lines, and `--suggested`, `--apply picks.csv` (columns `t_start` and `person`), `--at 83.4 --person child` or `--as-they-are` decide them.

When each participant talks
: The recogniser writes one line of words at a time, so its lines never overlap, and it leaves out most short sounds such as "mm-hm" or laughter. On a shared microphone MACAW therefore takes when each participant talks from the separated voices, which can overlap, and places the recognised words in them. The turns, floor transfers, overlaps, interruptions and backchannels, the joint silences, movement while listening, and the pause or overlap before a line shown to a language model all rest on these times. A voice shorter than 0.2 s in which no word was recognised is taken for noise (`turns.min_voice_s`); the quality report states how many were left out, and `macaw export -f turns` lists them. The voice measures of each turn (pitch, jitter, shimmer and the like) rest on the stretches of it in which that participant's voice is the only one, and `turn_solo_share` gives the share of the turn they rest on, so that turns measured on little of themselves can be left out. Overlapping speech is found only where the voices were separated while both were talking, and a voice that holds two participants makes their talk look like one person's, so the overlap measures of such a recording are not to be trusted. Once a corrected transcript is imported ({ref}`transcript`), its times are used instead.

(transcript)=
### Transcript

{bdg-secondary-line}`optional`

**Export to ELAN** writes the transcript as an ELAN file. Words, boundaries and speakers can be corrected in ELAN, and the corrected file is read back with **Import a corrected transcript (.eaf)** on the same card. Speech the recogniser omitted is placed on a tier of its own so that it can be restored, with the reason it was left out on the tier below it; words that fell in none of the named voices are on a tier of their own without a participant. **Back to the recogniser's**, shown once a correction has been imported, returns to the automatic transcript and deletes the correction, after asking; importing the corrected file again restores it.

With a language model set under *Coding* ({ref}`coding`), **Ask the model for doubtful lines**, or `macaw transcript check -r dyad01`, has it read the transcript and list the lines that look misheard or invented, such as a phrase repeated many times or many words in a fraction of a second, and apart from them the lines that look cut off, a word or two that only make sense with the line before or after, each with a short reason. A line marked as cut off may still be what was said, since people do speak in single words; it points to where the recogniser may have split an utterance. The transcript itself is not changed. The ELAN export places these lines on tiers of their own, so that they can be checked against the recording while correcting. The model reads the text only and does not hear the recording: it misses errors that read naturally and may mark lines that are correct, so the list directs attention but does not replace listening.

### Speech acts

{bdg-secondary-line}`with language-model coding only`

The units the language model was uncertain about, together with a random sample of units it was certain about. Select the correct code for each and press **Save decisions**. The researcher's decision is stored alongside the model's. Outside the workbench, `macaw review --export queue.csv` writes the same units to a table with the model's votes for each code and the reason it gave for each answer; the decisions filled in there are read back with `macaw review --apply queue.csv`.

### Notes

Anything to remember about a recording, such as a start to cut or a step to run again, is written on the *Notes* card: tick its tags, write the note and press **Save the note**. A note changes nothing by itself. The tags offered are listed under `qc.note_tags` in *project.yaml* and can be changed there. Notes are listed in the quality-control report, and `macaw export` writes them beside the measures as `features_review_notes.csv`. From the command line: `macaw note -r dyad01 --tag rerun --text "pose again after naming"`.

### After a review

Once an item is resolved, press **Run** again; the recording continues from where it paused. Every decision is stored with who made it and when, and is listed in the quality-control report.

How often each check asks is set under *Checks by a person*; the labels above are the defaults. The remaining cards on the Review page (*What a model saw on the review frames*, *Pixels to centimetres* (or to the unit chosen), *Where people look*, *Your coding*) belong to optional features.

(results)=
## 7. Inspect the results

{bdg-primary}`MACAW does this` {bdg-warning}`You do this`

The Results page has two parts.

Quality review
: A run ends by carrying out the quality checks and writing the QC page of each recording whose results changed, together with a page for the project that links to them (`macaw run --no-report` leaves this out). It then makes the small copies the workbench plays, for each camera and for the recording, where none is current; a file that cannot be read is named and its copy left out. The page states when it was written. When a step has run or a person has decided something since, the Results page marks it as out of date, and **Write the QC page** (`macaw qc --report`) writes it again. The report lists what the automatic checks flagged (for example a transcript that does not seem to match its audio, a mouth that does not move while its owner is said to be speaking, participants the tracker repeatedly lost, or a pitch track that jumps by an octave), every decision made by the software or by a person, an overview of each participant's speech, movement, distance and codes on a common time axis, the meaning and unit of every measure, and a set of frames to inspect. These frames include the moments the checks pointed to and a random selection, so that ordinary moments are inspected as well. The review is thus based on a sample rather than on every frame. A model that reads pictures can check these frames first ({ref}`model-look`). Beside the pages, in the project's *reports* folder, `qc_<recording>_decisions.csv` lists each decision of the page's Decisions section with who made it (the software, a person, or still waiting), `decisions.csv` gathers them for every recording, and `qc_summary.csv` gives each recording's counts of failures, warnings and notes and the checks still waiting for a person. Every run, and every `macaw qc --report`, also writes `status.csv`: the Overview's grid as a table, with a row for each recording and a column for each step (`current`, `stale`, `new`, `held` while waiting for a person, or `failed`) and for each check by a person (`waiting`, decided by a `person` or left to the `software`, `none` when there was nothing to check, or `new` when not reached), with its data dictionary beside it.

Measures
: Select a step and a measure to plot it for each participant across the recording. A measure that is one number per recording is listed per participant, beside its value within each segment ({ref}`segments`). Each measure is labelled with its unit. Measures in three dimensions are shown in the project's unit of length; measures in pixels remain in pixels, since converting them holds only under the condition described in {ref}`scale`.

```{figure} screens/results.png
:width: 100%
:alt: The Quality review card, with a button to open the QC page and when it was written, above the Measures card, where pose.kinematics and right_wrist_speed are chosen and the speed of each participant's right wrist is plotted in pixels a second across the recording.

The Results page of a recording, with the speed of each participant's right wrist across the recording.
```

:::{note}
When a result looks wrong, adjust the relevant setting and run again. Only the steps that depend on that setting are recomputed.
:::

## 8. Export the data

{bdg-success}`What you get`

Run one of the following commands in the project folder. Each reports where it saved its files.

`macaw export`
: One table (CSV) containing every measure for every participant over time. Measures in metres, and measures in pixels for recordings with a pixel scale, are also given in the project's unit of length ({ref}`scale`). Values within named segments carry the segment's name ({ref}`segments`). A data dictionary beside the table describes each of its columns, including what an empty cell means ({ref}`data-dictionary`). With `--long`, one row per measure and value, each row also names the camera its measure was taken on; the default layout, one column per measure, leaves the camera out.

`macaw export -f parquet`
: The same table, with the same data dictionary, as a Parquet file, which is smaller and faster to read than a CSV when measures are exported frame by frame; R reads it with the arrow package.

`macaw export -f sequence`
: For each participant, whether they are speaking at each second, for sequence analysis; `--of floor` gives whose turn it is, and `--of annotations` the codes, a series for each participant, tier and coder. Each recording is sampled over its own analysed part, a step at least half in a stretch cut out ({ref}`cut-out`) has no value, and a participant who never speaks still has a series.

`macaw export -f eaf`
: One ELAN file per recording containing the machine codes, as a starting point for manual coding, which can be imported again ({ref}`own-coding`), and the marks made on the Segments and Signals pages ({ref}`marks`) on tiers of their own, one set of tiers per person who set them, with that person as the tier's annotator. A mark of a moment is 40 ms long there, as ELAN holds no annotation without length, and marks that overlap take a further tier; importing the file leaves the marks out, since `marks.csv` keeps them. Every linked file is placed by its offset, so all play in step in ELAN. ELAN accepts no negative offset, so its time 0 is the moment the last file began; the file records that moment, and importing it again puts every time back on the recording's clock. Codes that start before that moment are not in the file, and the export says how many. A drift correction is not carried into ELAN, and the export names any file it concerns.

`macaw export -f skeleton`
: Each participant's body keypoints frame by frame, one CSV per recording, in pixels with the detector's confidence for each point. With several calibrated cameras ({ref}`three-d`), a second file gives the points in metres.

`macaw export -f video`
: A copy of each camera's video with the participants hidden, for showing or sharing. By default every head that was found is blurred and the rest of the picture stays; `--hide everything` leaves only the skeletons on a plain ground. The sound is left out unless `--sound` is given, since a voice identifies a person. Beside each copy, `_not_hidden.csv` lists, in seconds of the copy, when a named participant had no blur, in the picture and not found or out of it.

  :::{important}
  A head is blurred only where the body was found. It stays blurred for one second before, after and across a moment in which it was not, but a participant missed for longer is shown as filmed, as is anyone the pose step never found. Beside each copy, a table lists the stretches in which a named participant had no blur, whether out of the picture or missed. Bodies, clothes, the room and any sound kept remain as recorded, so a blurred copy is harder to recognise, not anonymous. Watch each copy before it leaves the laboratory.
  :::

`macaw export -f transcript`
: Every recording's transcript as one table of utterances, a table of the recognised words with their times, and a table of what was left out of the transcript and why: speech louder on another participant's own microphone (with by how many decibels), speech in the voice of someone heard only on a shared microphone, words that fell in none of the named voices, and lines outside the prepared track. Utterances from a participant's own microphone also carry the numbers the bleed checks gave them, so that the margin in `text.crosstalk_margin_db` can be judged against both sides, together with the loud level of the speaker's microphone (`gain_db`) and whether it lay so far below the loudest that it was treated as a microphone nobody spoke into (`gain_raised`), the usual reason when all of a participant's speech was left out. With `text.embedding_model` set, a further table gives the sentence embedding of each utterance, one column per dimension.

`macaw export -f turns`
: The turns with their text, the transitions between them with their kind (gap, overlap, interruption, hold, backchannel or an attempt to cut in), and every stretch of talk the turns rest on, including the short voices taken for noise and left out.

`macaw export -f voices`
: On a shared microphone, the voices as the diarizer heard them, with the participant each voice was given to.

`macaw export -f judge`
: Each answer of the language model judge ({ref}`coding`): the code and reason it gave for each unit in each repeated sample, or why the answer gave no usable code, and for each unit the code the samples settled on with the votes behind it.

`macaw export -f warnings`
: The warnings of the quality checks for every recording, each value a warning gives in a column of its own, and the moments the checks point to.

`macaw export -f marks`
: The marks made on the Segments and Signals pages ({ref}`marks`), with their start, end, length (0 for a moment) and note.

Each of these six writes a folder of tables, each table across all recordings with a data dictionary beside it.

`macaw export -f signals` and `macaw export -f nirspipe`
: Signals recorded alongside, such as fNIRS, with the measures on each file's own samples, and events and stretches to leave out for nirspipe ({ref}`signals`).

`macaw analyze`
: The project's own analyses, each run on every recording and named segment, one table each in the `analysis` folder ({ref}`analysis`).

`macaw methods`
: A Methods section describing the steps that were actually run, with references.

Every run records its settings and the software versions it used, so that the same data set can be reproduced later.
