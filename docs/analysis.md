(analysis)=
# Analyses of your own

MACAW describes each recording. Indices that relate two series or reduce one to a number, such as the synchrony of two people's movement or how often one person responds to another within a few seconds, depend on choices that belong to the study: the window, the lag, the control they are compared with. Such an index is written as a Python function in the project's `scripts` folder, and `macaw analyze` runs it on every recording and on each of its named segments ({ref}`segments`), with the same measures, codes and tables that `macaw export` gives. Each analysis writes one table, with a data dictionary beside it.

## Writing an analysis

```console
macaw new-analysis movement_sync
```

writes `scripts/movement_sync.py`, a working analysis to adapt: for each two people, the correlation of their series of one frame measure.

```python
def movement_sync(data, feature="motion_energy"):
    frames = data.features([feature], scale="frame")
    if frames.empty:
        return None
    series = frames.pivot_table(index="t_start", columns="subject_id", values=feature)
    ...
    data.describe("r", f"Pearson correlation of the two people's {feature} over those frames.")
    return pd.DataFrame(rows)
```

It is run by an entry under `analysis` in `project.yaml`:

```yaml
analysis:
  - name: movement_sync
    method: movement_sync.movement_sync
    feature: motion_energy
```

`name`
: Names the analysis and its table, `analysis/movement_sync.csv`: lower case, digits and underscores.

`method`
: The function, as `file.function`, the file being in the `scripts` folder.

Every further key is a setting, passed to the function by name; `name` and `method` belong to the entry, so the function does not take arguments of these names. A setting the function does not take, an argument without a default that the entry does not give, and a function that cannot be found are reported for every analysis before any of them runs. Several entries may name the same function with different settings, each under its own name.

```console
macaw analyze
```

runs every analysis on every recording; `--only movement_sync` runs one, and `-r` limits the table to some recordings. One of `macaw run` and `macaw analyze` writes to a project at a time; the one started second stops with a message.

## What the function receives

The function's first argument holds one recording, or one named segment of it:

`data.features(names, scale)`
: The measures as `macaw export` gives them, one column per measure, including those also given in the project's unit of length ({ref}`scale`). `names` lists the measures and `scale` keeps one kind of row (`frame`, `event`, `window` or `recording`); either can be left out. With `wide=False`, one row per measure and value, which names the camera each was taken on.

`data.codes(tier, annotator)`
: People's and the language model's codes, one row per coded interval, with its tier, label and annotator; `tier` and `annotator` keep those of one tier or one coder.

`data.table(name)`
: One of the tables `macaw export -f` writes in a folder: `utterances`, `words`, `dropped`, `embeddings`, `turns`, `transitions`, `talk`, `voices`, `samples`, `units`, `warnings`, `candidates` or `marks`.

`data.sequence(of, step_s, tier, annotator)`
: A state for each series on a grid of `step_s` seconds (1 s unless given) from the start of the span, as `macaw export -f sequence` gives it: `speech`, one series per participant, speaking or `none`; `floor`, whose turn it is or `overlap`; or `codes`, one series per participant, tier and coder, the code covering most of each step, of the tier and coder given where they are. A step at least half in a stretch cut out has no state.

`data.recording_id`, `data.segment`, `data.entities`, `data.people`
: The recording, the named segment (`None` for the whole recording), the entities read from the recording's name (`group_id`, `session_id`, `task`, `run`) and the participants.

`data.start_s`, `data.end_s`, `data.cuts`
: The span analysed, on the recording's clock, and the stretches cut out of it ({ref}`cut-out`), which hold no frames.

`data.others()`
: The project's other recordings, each in the same form, for a control such as the same measure between people never recorded together. For a named segment, the other recordings that have a segment of the same name, as that segment. Where the recordings it offers change, for example as recordings are added, the analysis runs again.

`data.describe(column, meaning, unit)`
: Says what a column of the result means, for the data dictionary.

Within a named segment, the measures are the segment's own summaries and the frames, events and windows that start inside it; codes are cut at the segment's edges; a table keeps the rows that start inside it, so rows without a time, such as a warning about the whole recording, appear on the whole recording only; and a sequence starts at the segment's start.

The function returns a table (a pandas `DataFrame`), a dictionary for a single row, or `None` for no rows. A named index, as `groupby` leaves it, becomes a column; an unnamed one is dropped. Each column holds values of one kind, numbers or text. MACAW places `recording_id`, `group_id`, `session_id`, `task`, `run` and `segment` in front of the result, so the result does not use these names itself.

## Results

`analysis/<name>.csv` holds the rows of every recording and segment, and `analysis/<name>_dictionary.csv` and `.json` describe its columns: those a function described with `data.describe` in its own words, and the others as given by the function. An error on one recording or segment, including a result that cannot be stored, is reported with the line of the function's file it came from; the table still holds the other recordings, and `macaw analyze` ends with an error status. The project's page of the quality-control report lists each analysis with whether its table is up to date and every recording or segment it failed on, and `macaw analyze` writes that page again where one exists.

A recording or segment is analysed again only where the entry's settings, the function's file, its span, cut stretches or participants, or anything the function read has changed since; otherwise its earlier result is used. A change to another file that the function's file imports is not noticed: `macaw analyze --again` runs everything again. `macaw run` also brings the analyses up to date when it ends, once no step has failed and none waits for a person, with the same output folder and settings given to it.

The Analysis page of the workbench lists each analysis with its function and settings and whether its table is up to date: *current*; *changed* when its settings, its function, the project's recordings, the unit or scale, or the results it may read have changed since it ran, or when it last ran on some recordings only (`-r`); *failed* with the recordings it failed on and why; *cannot run* when its function cannot be found or loaded, with why; or *not run*. **Run the analyses** runs `macaw analyze` in the background, showing its command and latest output under the list until it ends, when the list is drawn again; and below, the table of the analysis chosen shows its first rows, with links to the file and its data dictionary. Where the settings list analyses, the Overview has a tile counting those up to date.

```{figure} screens/analysis.png
:width: 100%
:alt: The Analysis page: the Analyses card lists three analyses with their function, settings, state (current, changed, failed), rows and when each was written, with the two recordings or segments one of them failed on and why; below, the Table card shows the first rows of the one chosen, with buttons to open the table and its dictionary.

The Analysis page, with three analyses of a project, one of them failed on a recording, and the table of the first.
```

The Methods (`macaw methods`) name each analysis with the function and settings its table was computed with, and the recordings it was computed for; what the function computes is for the study to describe there.

:::{important}
Every file in the `scripts` folder is executed as Python whenever MACAW reads the project ({ref}`extending`). An analysis reads only what `macaw export` gives; whether an index holds for the data, for example whether the measure is comparable across the recordings it is computed for, remains for the study to decide, and the data dictionary of each measure states the conditions under which it holds.
:::
