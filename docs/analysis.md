(analysis)=
# Analyses

MACAW describes each recording. Indices that relate two series or reduce one to a number, such as the synchrony of two people's movement or how often one person responds to another within a few seconds, depend on choices that belong to the study: the window, the lag, the control they are compared with. MACAW provides the most common of them as built-in analyses, each with the settings most often reported in the literature as its defaults; any other is written as a Python function in the project's `scripts` folder. `macaw analyze` runs each analysis the settings list on every recording and on each of its named segments ({ref}`segments`), with the same measures, codes and tables that `macaw export` gives. Each analysis writes one table, with a data dictionary beside it. Each number is computed within one recording or segment; comparisons between recordings and the statistical models that make them remain with the study.

## Built-in analyses

A built-in analysis is named by its key in `method`; every other key of the entry is one of its settings, and a setting left out takes the default given below.

```yaml
analysis:
  - name: movement_sync
    method: synchrony
    series: upper_body_speed
  - name: answers
    method: responses
```

### Synchrony

`method: synchrony` computes the synchrony of each two participants' series of one frame measure as windowed lagged cross-correlation (Boker et al., 2002; Kleinbub & Ramseyer, 2021). Each series is averaged to `rate_hz` and smoothed with a moving average over `smooth_s`, the average at the series' ends and next to gaps taken over the samples present. In consecutive non-overlapping windows of `window_s`, the Pearson correlation of the two series is computed at every lag up to `max_lag_s` in either direction, over the samples both series have, Fisher-z transformed, and taken as its absolute value. A window in which either series has less than `min_valid` of its samples, for instance because a person was out of view, is left out, and gaps are never filled in.

`series`
: The frame measure, such as `upper_body_speed` or `motion_energy` ({ref}`measures`). There is no default: the study states what is synchronised.

`window_s`, `max_lag_s`
: 30 s and 3 s.

`rate_hz`, `smooth_s`
: 10 Hz and 0.5 s; `smooth_s: 0` leaves the series unsmoothed. `rate_hz` may not exceed the measure's own frame rate: the steps between its frames would stay empty and every window would be left out, so the analysis stops and says so.

`min_valid`
: 0.8, the share of a window's samples each series needs.

`controls`
: 1000, the largest number of shuffles and of pseudo pairs drawn for each control.

One row per two participants gives `windows`, the windows used; `mean_z`, the mean over lags and windows; `peak_z`, the mean over windows of each window's largest value (Boker et al., 2002); and `peak_lag_s`, the median lag of that largest value, positive where `subject_id_b` follows `subject_id`. Each of `mean_z` and `peak_z` is compared with two controls, each giving a p value (the share of control values, the pair's own included, at or above the pair's) and an effect size (the pair's value less the controls' mean, over their standard deviation):

- *shuffled* (`_shuffled_p`, `_shuffled_es`, `shuffles`): the pair's own windows shuffled so that every window of one person meets another window of the other (Ramseyer & Tschacher, 2011). With n windows there are no more than about n!/e shuffles, so a short recording cannot reach a small p.
- *pseudo* (`_pseudo_p`, `_pseudo_es`, `pseudo_pairs`): a person of `subject_id`'s role and a person of `subject_id_b`'s role from two other families, in recordings of the same task and, within a named segment, the same segment (Bernieri et al., 1988), over those of the pair's own windows that both of them have, so that the pair and the pseudo pairs are averaged over the same times. The family is the recording's `group_id` and the task its `task`, as the recording folder pattern names them; a recording that names no family counts as a family of its own.

:::{important}
The series has to measure each person alone: motion energy holds only where each person's region shows that person and nothing else that moves. The shuffled control holds only where the task gives the two people no timing in common. On a task that starts or proceeds the same way for everyone, windows matched in time are alike for that reason alone, and the shuffled control finds pairs synchronous more often than chance allows; the pseudo-pair control keeps this common timing in its pairs and holds there, but needs recordings of the same task from other families.
:::

### Responses

`method: responses` counts, for each two participants and each direction, how often one answered the other within a window. Each stretch of talk of `subject_id_b` (`of: speech`), or each of their intervals in a tier of codes (`of: codes`), is a bid. A bid is answered where `subject_id`'s next stretch or interval starts before the bid's end plus `window_s`, and before `subject_id_b` starts again, and lasts past the bid's end: an answer that starts while the bid is still under way, such as an overlapping reply, counts, and one that lies within it, such as a backchannel, does not.

`window_s`
: 5 s, the window within which LENA counts a conversational turn.

`of`, `tier`, `annotator`
: `speech` reads the stretches of talk the turns rest on (the `talk` table that `macaw export -f turns` writes); `codes` reads the intervals of one tier, by one coder where the tier has several.

One row per direction gives `bids`, the bids whose next `window_s` could be observed whole; `unobserved`, those whose window ran into a stretch cut out or past the end of the span, which are left out; `responded`; `rate`; and the median and mean latency from a bid's end to its answer, negative where the answer began before the bid ended.

### Convergence

`method: convergence` computes acoustic-prosodic entrainment (Levitan & Hirschberg, 2011) from the turns on either side of each change of speaker, as `prosody.turn_pairs` gives them ({ref}`measures`), for each direction and voice measure:

- `proximity`: the mean absolute difference between the new speaker's turn and the previous speaker's turns at other changes (`nonadjacent_diff`), less that between the two adjacent turns (`adjacent_diff`); positive where a turn lies closer to the turn it answers than to the other speaker's turns in general.
- `convergence_r`: the Pearson correlation of the adjacent difference, negated, with time; positive where the two speakers' turns grow closer over the span.
- `synchrony_r`: the Pearson correlation between the two adjacent turns across the changes of speaker.

`measures` lists the turn measures, such as `[turn_f0_mean_hz, turn_speech_rate_wps]`; all of them by default. Intensity, shimmer, the harmonics-to-noise ratio and cepstral peak prominence depend on the microphone and its distance from the speaker; they are standardised within each speaker first (`standardised`), so their differences are in that speaker's standard deviations.

### Lag sequences

`method: lag_sequences` is a lag sequential analysis (Bakeman & Quera, 2011) of events in the order they start: each stretch of talk, named by its speaker (`of: speech`), or each coded interval of one tier, named by its participant and code (`of: codes`, with `tier` and, where the tier has several coders, `annotator`). Where nothing goes on for `pause_s` or longer (2 s; `null` for none), a `pause` event is placed between the events, as in measures of reciprocal vocal contingency, so that two utterances far apart in time are not read as one following the other. No sequence crosses a stretch cut out.

For each two kinds of event, the table gives how often the `target` came `lag` events after the `given` one (`lag` 1 by default), the conditional probability, the count expected were the two unrelated, the adjusted residual, read as a z score, and Yule's Q. A pause comes only before an event, so at lag 1 a pause never follows a pause; that cell is ruled out, the expected counts are fitted without it by iterative proportional fitting (quasi-independence; Bakeman & Quera, 2011), the adjusted residuals are the standardized residuals of that fit, and Yule's Q is taken relative to the odds ratio the expected counts give. Without pauses, or at a larger lag, these are the usual expected counts, adjusted residuals and Yule's Q.

### State transitions

`method: state_transitions` reads the joint state of the participants in steps of `step_s` (0.5 s), as `data.sequence` gives it: who is speaking (`of: speech`), whose turn it is (`of: floor`) or each participant's code in a tier (`of: codes`, with `tier` and, where the tier has several coders, `annotator`; a participant with no code in the span is in the state `none`, so the states are named alike in every recording). For each two joint states, the table gives how often one gave way to the other in the next step, staying in a state included, and the share of the steps out of the first state that went to the second. A step at least half cut out breaks the chain. The probabilities depend on `step_s`: the shorter the step, the more often a state follows itself.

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

The Methods (`macaw methods`) name each analysis with the settings its table was computed with and the recordings it was computed for. For a built-in analysis they describe what was computed and cite the method; what a function of the project's own computes is for the study to describe there.

:::{important}
Every file in the `scripts` folder is executed as Python whenever MACAW reads the project ({ref}`extending`). An analysis reads only what `macaw export` gives; whether an index holds for the data, for example whether the measure is comparable across the recordings it is computed for, remains for the study to decide, and the data dictionary of each measure states the conditions under which it holds.
:::

## References

Bakeman, R., & Quera, V. (2011). *Sequential analysis and observational methods for the behavioral sciences*. Cambridge University Press.

Bernieri, F. J., Reznick, J. S., & Rosenthal, R. (1988). Synchrony, pseudosynchrony, and dissynchrony: Measuring the entrainment process in mother-infant interactions. *Journal of Personality and Social Psychology, 54*(2), 243–253.

Boker, S. M., Rotondo, J. L., Xu, M., & King, K. (2002). Windowed cross-correlation and peak picking for the analysis of variability in the association between behavioral time series. *Psychological Methods, 7*(3), 338–355.

Kleinbub, J. R., & Ramseyer, F. T. (2021). rMEA: An R package to assess nonverbal synchronization in motion energy analysis time-series. *Psychotherapy Research, 31*(6), 817–830.

Levitan, R., & Hirschberg, J. (2011). Measuring acoustic-prosodic entrainment with respect to multiple levels and dimensions. In *Proceedings of Interspeech 2011* (pp. 3081–3084).

Ramseyer, F., & Tschacher, W. (2011). Nonverbal synchrony in psychotherapy: Coordinated body movement reflects relationship quality and outcome. *Journal of Consulting and Clinical Psychology, 79*(3), 284–295.
