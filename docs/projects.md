# Segments, exports and extensions

This page covers parts of a recording analysed on their own, the description written beside every export, processing on a computing cluster, and new processing steps written for a study. Settings given as a block can be pasted into the *project.yaml* box on the settings page and adapted to the study.

(segments)=
## Several parts of one recording

When a recording contains several phases, for example free play followed by clean-up, each phase can be named as a segment. Every measure that is a single number per recording, such as each participant's share of the talk, the number of turns or the median floor transfer offset, is then also computed within each segment. The recording is still processed as a whole: transcription, the separation of voices and the tracking of participants use the full recording, and decisions such as which voice belongs to whom are made once and hold in every segment.

### Marking segments

On the Segments page, select the recording and press **Make a copy to play here**. Under the player, drag along an empty stretch of the *Segments* lane to make a segment, drag its edges or its middle to change it, and click it to name it or to set its ends to the hundredth of a second; **Start here** and **End here** set an end to where the player stands. Each change is saved when the mouse is released. The loudness of the sound is drawn behind the lane, so pauses and changes of activity are easy to find. All segments of the recording are listed as a table below the strip.

```{figure} screens/segments.png
:width: 100%
:alt: The time strip of the Segments page: the analysed part, and three named segments in a lane below it with their lengths, followed by the same segments as a table.

The time strip of the Segments page with three segments, and the table below it.
```

Segments can also be written directly into the file `segments.csv` next to `project.yaml`, one row per segment, which is convenient when the times come from session logs:

```text
recording,segment,start_s,end_s
dyad01,free_play,35,335
dyad01,clean_up,350,470
dyad02,free_play,28,330
```

Times are in seconds from the start of the recording's main video (with several devices, of the file the others are aligned to). Segments may overlap, and a recording without rows is summarised only as a whole. After saving, press **Run**: only the summaries within the segments are computed, so a segment can be moved without processing the recording again.

(marks)=
### Marks

Below the *Segments* lane, the *Marks* lane holds what a researcher notes while watching, such as an experimenter entering the room or a toy falling out of reach. Each mark is stored with the name entered under *Your name* at the top of the workbench, and the lane accepts no mark until a name is entered. Dragging along an empty stretch of the lane marks a stretch; pressing M marks the moment at which the player stands, playing or paused (not while typing in a field). A new mark takes the name of the previous one. Clicking a mark selects it, to rename it, write a note, change its times (a moment has one time, *At*, which **Here** sets to where the player stands) or remove it. Marks are saved in `marks.csv` next to `project.yaml`, one row per mark with the columns `recording`, `mark`, `start_s`, `end_s`, `note` and `by` (who last set it), on the recording's clock; a moment has the same `start_s` and `end_s`. In a table written by hand, `note` and `by` may be left out. The Signals page edits the same marks, and the Review page shows them beside the codes without editing them.

Marks change no measure, except those whose name is listed to be cut out ({ref}`cut-out`). `macaw export -f marks` writes them as one table across the recordings, and `macaw export -f eaf` puts them in each recording's ELAN file. A mark whose name is that of an event a signal file recorded is used to place that file on the recording's clock on the next run ({ref}`signals`).

### How a segment is summarised

:::{important}
A segment is summarised as if the recording had been cut at its edges. An utterance, turn, code, look or blink that crosses an edge counts only with its part inside, a word belongs to the segment in which its middle falls, and turns, pauses and floor transfers are formed again from what remains, so a pause across an edge belongs to neither segment. Rates are per minute of the segment. Values scaled to a participant's level over the whole recording, such as relative pitch, keep that reference. A short segment rests on few turns and events, so measures from short segments call for caution.
:::

Several of the quality report's checks are made again within each segment, with the same thresholds as for the whole recording: on turns, too few turns, floor transfers, or turn pairs for the entropies, a participant who never takes a turn or never takes the floor, one participant holding most of it, and heavy overlap; on speech, a participant with nothing transcribed, low recogniser confidence, or too few voiced frames; on tracking, a participant detected in too few frames, lost and found again too often, or not detected at all. Their warnings are listed under the segment. The other checks concern the whole recording.

### Segments and the analysed part

The analysed part, set by *Task starts at* and *Task ends at* or by dragging the two handles of the *Analysed* lane on the Segments page, restricts what every step reads, and changing it processes the recording again from the start. Segments only add summaries within the analysed part. A segment that reaches outside it is left out, and the quality report says so.

(cut-out)=
### Stretches cut out

A stretch inside the analysed part that should not be analysed, for example while a sibling is in the room or while the experimenter talks with the parent, is marked on the *Marks* lane and its name listed under `segment.cut_marks` (*Marks cut out* in the settings):

```yaml
segment:
  cut_marks: [cut]
```

Every stretch marked with one of these names is then cut out as if it had not been recorded. In the prepared copies its sound is silent and its picture black, and the recording's clock stays as it was, so the times of everything before and after it are unchanged. The voices on a shared microphone are the one exception: they are told apart on the whole of its sound, so moving a stretch cut out does not change which voice is whom, and their turns within the stretch are then left out. The voices kept are those that speak longest outside the stretches cut out, so a voice heard only in them, such as an experimenter's, takes no participant's place and is not asked about. Nemotron tells the voices apart as it would with nothing cut out. pyannote, otherwise told how many voices to find, is allowed one more once a stretch is cut out, so the first stretch cut out can divide the speech among the voices a little differently; names already given carry over where the voices still agree, as after any new separation ({ref}`review`), and are asked for again where they do not. The list belongs in `project.yaml`: which recordings lose a stretch is decided by their marks, and naming marks to cut leaves a recording without such marks as it was. Adding, moving or removing such a mark processes the recording again from the start, as changing the analysed part does, and the Segments page states how many seconds of the analysed part the marks cut out. A moment with one of these names cuts nothing, as the Segments page says when it is saved.

:::{important}
Time cut out counts as missing, not as silence. Rates and shares are of the time kept, for example turns per minute, a participant's share of the talk or the share of frames in which a face was found. Each part kept is treated as a recording of its own: no turn, pause, floor transfer, turn pair or other sequence is formed across a cut, and sliding windows lie within one part. Utterances whose middle falls in a cut are left out of the transcript, frames in a cut have no rows in the exports, and in `macaw export -f sequence` a step at least half in a cut has no value. A segment is summarised over its part kept, and a segment wholly cut out is left out.
:::

Tracking does not carry across a cut: each object followed ({ref}`objects`) is looked for again by name in each part kept, and the times at which it was found again are shown with its start on the Review page. A model rating whole recordings ({ref}`ratings`) is given only the utterances and frames of the parts kept and is told how many minutes were kept. The measure `cut_out_s` of `prep.media` gives the seconds cut out of the analysed part and of each segment; it is present only for recordings with stretches cut out. The quality report lists the stretches, and `macaw methods` states how many seconds were cut out of how many recordings and that they were treated as missing.

When the voices on a shared microphone are reviewed and a further voice is found ({ref}`step 6 <review>`), **Cut that part out** marks each stretch in which that voice speaks, under the first name in `segment.cut_marks` (or under `cut`, which it then adds to `project.yaml`), and opens the Segments page on the recording, where the marks can be checked and adjusted before the next run. That run tells the voices apart on the whole sound as before and leaves out the further voice's turns with the stretches cut out; the names already given carry over where the voices still agree with those named, as after any new separation.

### Results

`macaw export` adds a `segment` column, which is empty for values of the whole recording and holds the segment's name for values within a segment. With `macaw export --scale recording`, each participant has one row for the whole recording and one for each segment. The quality report lists the segments, the warnings within each and their measures in a section of its own, the Results page shows a measure's value within each segment beside the whole recording, `macaw methods` describes how the segments were summarised, and `macaw agreement --segment` compares coders within a segment.

(data-dictionary)=
## The data dictionary of an export

`macaw export` writes a data dictionary beside the table, for example `features_dictionary.csv` beside `features.csv`, and the same content as `features_dictionary.json`, a sidecar in the style of BIDS keyed by column name with the keys `Description` and `Units` and the fields below. It describes only the columns of that export, under the settings with which its recordings were processed, so that it can be archived and shared with the table. In the long layout, where the measures are values of the column `feature`, each measure has an entry of its own after the columns of the layout.

| Field | Content |
|---|---|
| `column` | The name of the column, or of the measure in the long layout. |
| `meaning` | What the column holds. |
| `unit` | Its unit, where it has one. |
| `who` | Whose rows hold the measure: `person` (one participant, in `subject_id`), `pair` (two participants, in `subject_id` and `subject_id_b`) or `recording` (the recording as a whole). |
| `rows` | Which rows hold it: `frame`, `event`, `window`, `recording` (the whole analysed part) or `segment` (a named segment, {ref}`segments`). In the wide table a measure has no value in rows of another kind; a measure given per frame, for example, is empty in the row of the whole recording. |
| `aggregation` | How the step proposes that values of the measure be combined over a longer span. |
| `missing` | What an empty cell means in a row of the measure's own kind, for example that no face of the participant was found in that frame, as opposed to an action unit that was not active; for counts and proportions, also what a value of 0 means. |
| `step`, `backend` | The step and the model or library that computed the measure, with their versions and the version of pymacaw that wrote the dictionary; a program the library ran, such as Praat, follows in parentheses with its version. |
| `settings` | The settings of the step that bear on the measure. Where recordings were processed under settings of their own (`recordings/<recording>.yaml`), each variant is listed with its recordings. A note to the language model given by task is listed once, with the note of each task. |
| `comparable_across_people` | Whether values may be compared between participants; loudness, for example, depends on each participant's distance to the microphone. |
| `comparable_across_backends` | Whether values from different backends may be pooled; action units of different face models, for example, may not. |
| `validation` | How the measure has been checked: `none`, `synthetic` (against data generated with known values), `against_reference` (against a reference tool or annotation) or `published` (a published validation of the method). |
| `converted_from` | For a measure given in the project's unit of length ({ref}`scale`), the measure in pixels or metres it was converted from. |

A measure computed by a step of the lab's own ({ref}`extending`) that does not state what its empty cells mean is marked accordingly.


(cluster)=
## Large projects on a computing cluster

MACAW can run on a computing cluster that uses Slurm, with one job per recording. Describe the cluster in a file `hpc.yaml` next to `project.yaml`, starting from the template included in the package (`macaw/config/hpc.yaml`): the partitions, the graphics card to request, the commands that load modules and activate the Python environment, and a shared folder for model weights. Then, on a login node:

```bash
macaw hpc prefetch-models -c project.yaml
macaw hpc generate -c project.yaml
```

The first command, run once, downloads the model weights into the shared folder, as the jobs themselves run offline. The second writes the job arrays and prints the command that submits them. Steps that need a graphics card and steps that do not run in separate job arrays, and each recording proceeds to its next array by itself. A recording that pauses for a review waits there; once the review is done, run `macaw hpc generate` again, which leaves out whatever has finished. A closing job, run once every array has ended, merges what they wrote; lists what failed, what did not finish (a step the scheduler stopped at its time or memory limit, the steps after it that never started, and a step left out of the jobs, such as model judgments from a model reached over the internet) and which of the recordings the run was generated for wait for a person; writes the quality-control pages; and, where every step finished and no one waits, brings the project's analyses up to date ({ref}`analysis`). It runs with the `data_manage` tier of `hpc.yaml`, whose time and memory then have to cover the analyses too: an analysis keeps up to 1.5 GB of the tables it has read (a single larger table whole), besides what its own function holds, so the 4 GB given by default may need raising. Where nothing is left to run, `macaw hpc generate` names each analysis that is not up to date with its state, which `macaw analyze` brings up to date once no recording waits for a person; an analysis that failed is listed with the recordings it failed on and why, and one that cannot run with why.

:::{note}
Cluster execution has not yet been tested on a production cluster. Please report any problems.
:::

(extending)=
## Extending MACAW

The `scripts` folder of a project can hold, besides measure functions, whole new processing steps and new backends for existing steps, used without installing anything. `macaw new-extractor` and `macaw new-backend` write a working example; copying its `extractor.py` or `backend.py` into the `scripts` folder is sufficient.

:::{warning}
Every file in the `scripts` folder is executed as Python whenever MACAW reads the project. Place only trusted files there.
:::
