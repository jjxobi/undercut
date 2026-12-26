# moving lap data off fastf1

## why

formula 1 put the live timing archive behind authentication. every request to
`livetiming.formula1.com/static/...` now answers 401, for 2018 as much as for
2026, and fastf1 3.9 and up sign in with an f1tv subscription token to get
past it. an account without an active f1tv access plan still gets a 401, so
the archive is effectively a paid source now.

openf1 serves the same underlying timing feed, free, with no key and no
sign-up. it covers 2023 onwards. verified against the 2026 australian grand
prix: stints carry `compound` and `tyre_age_at_start`, laps carry
`lap_duration` and all three sector durations, and there are separate feeds
for pit stops, weather, positions and race control.

the tradeoff is coverage. openf1 has nothing before 2023, so 2018 to 2022 can
never be rebuilt from it. that lap data is already unrebuildable from fastf1
too without paying, which means the parquet files in `data/processed/` are the
only copy that exists. worth keeping a backup outside the repo.

## scope

openf1 becomes the source from 2026 on. everything already committed stays as
it is, built from fastf1. 2025 exists in both sources, so it serves as a
free check on the mapping without touching any committed data.

## shape

`modeling/ingest/openf1_source.py` mirrors `fastf1_source`: a
`load_race_session(season, round)` plus `laps_frame`, `track_status_frame` and
`weather_frame`.

`stints_frame` and `pit_stops_frame` move to `modeling/ingest/lap_tables.py`.
both are pure transforms over an already built laps frame with nothing
fastf1-specific in them, and leaving them where they are would force the
openf1 path to import fastf1 to reach them.

`build_dataset` gains `_source_for_season(season)` and
`OPENF1_FIRST_SEASON = 2026`. the rest of `build()` does not change, and
neither do any of the models, because the frames keep the same columns.

## resolving a round to a session

openf1 keys sessions by `session_key`, not by round number. the jolpica
schedule already gives a date per round, so a round resolves to the race
session whose `date_start` falls on that date. matching on list order would
break on a cancelled or rescheduled round; matching on date does not.

seven requests per race across the endpoints above. the free tier allows 30
requests a minute, so a 24 round season refresh takes about six minutes.

## lap columns

| column | where it comes from |
| --- | --- |
| `Driver` | `drivers.name_acronym` by `driver_number` |
| `LapNumber` | `laps.lap_number` |
| `LapTime` | `lap_duration` as a timedelta |
| `LapStartTime` | `laps.date_start` minus the session start |
| `Time` | `LapStartTime` plus `LapTime` |
| `Stint`, `Compound` | `stints`, realigned to fastf1's boundaries |
| `TyreLife` | `tyre_age_at_start + (lap_number - realigned start) + 1` |
| `PitInTime` | `pit.date` minus the session start, on the stop's lap |
| `PitOutTime` | `pit.date` plus `pit_duration`, on the lap after the stop |
| `Position` | asof join on the position feed at lap end |

the `+ 1` on `TyreLife` encodes "including this lap", which is what
`accurate_laps` assumes when it requires at least 1. that part was checked and
holds.

what did not hold was taking openf1's stint ranges at face value. its
`lap_start` is the in-lap of the stop that created the stint, and that lap was
driven on the old tyre, so fastf1 keeps it with the previous stint and opens
the new one on the out-lap. checked over all 1006 laps of 2026 round 1:
realigning the boundaries agrees with fastf1 exactly on stint number, compound
and tyre age, while the raw ranges give tyre age right on only 27% of laps and
put the wrong compound on the first lap of every stint. that last part is the
damaging one, since it hands the degradation model a lap it reads as a
fresh-tyre lap when the rubber was already worn.

fastf1 sets `PitInTime` on the lap a driver pits and `PitOutTime` on the
following lap, and `pit_stops_frame` shifts the out time back by one to put
both on a single stop row. the openf1 mapping keeps that convention, and
`laps.is_pit_out_lap` cross-checks it.

`IsAccurate` has no openf1 equivalent. fastf1 defines it as the lap start and
end being known and the lap time not being affected by a pit stop or missing
data, so it gets rebuilt from the parts openf1 does give: all three sector
durations present, the lap is neither a pit-in nor a pit-out lap, and
`lap_duration` agreeing with the sector sum to within 0.5 seconds. that
starting tolerance is a guess at how much rounding and timing jitter the feed
carries, and the 2025 comparison sets the real figure: wide enough that it
does not discard laps fastf1 counted as accurate, tight enough that it still
catches laps with a missing sector.

## track status

fastf1 publishes a status code per lap. openf1 publishes timestamped race
control messages instead, so the codes get replayed out of them. across all of
2026 the vocabulary is small and closed:

| message | code |
| --- | --- |
| `SESSION STARTED` | 1 |
| `SESSION ABORTED` | 5 |
| `SAFETY CAR DEPLOYED` | 4, held through `SAFETY CAR IN THIS LAP` until a clear |
| `VSC DEPLOYED` | 6 |
| `VSC ENDING` | 7, then 1 on the clear |
| `TRACK CLEAR`, `GREEN LIGHT` | 1 |

no red flag ever appears as a track flag. a red flag shows up as
`SESSION ABORTED` and the restart as `SESSION STARTED`.

`track_status_frame` emits a row at each transition, which is the shape
`hazard_event_starts` already reads. the per-lap string on the laps frame
collects the distinct codes active during each lap's window, in first-seen
order, so a clean green lap comes out as exactly `"1"`. all three consumers
key on that: `accurate_laps` wants green exactly, `pit_loss` wants green on
this lap and the next, and `build_real_scenario` looks for 4 or 6 anywhere in
the string.

sector flags are ignored, which is a correction to an earlier assumption.
fastf1's yellow code comes from its own status feed rather than being built
up out of sector flags, so folding those in reports a yellow where fastf1
reports none. the replay was checked against the committed 2026 round 1 laps,
1006 of them matched: ignoring sector flags agrees with fastf1 on 97.6% of
laps and reproduces its green-lap count of 879 exactly, while folding them in
agrees on 90.4% and reports 877. the dominant mismatch was an extra 2 that
fastf1 never carries, for instance 6271 against 671 on 27 laps and 62 against
6 on 22.

two of the 25 race sessions in 2026 answer 404 for race control. when race
control is missing the whole round is skipped rather than written with null
statuses, because nulls would quietly drop those laps from the degradation fit
while still counting toward lap coverage, and the guard in `fetch_data.py`
would never see it.

## timestamps

openf1 mixes formats inside a single feed. some rows carry fractional seconds
and others do not, so pandas infers a format from the first row and then
raises partway through. every conversion of a feed column needs an explicit
ISO8601 format. parsing one value at a time is unaffected, which is why the
status replay never hit it.

## failures

requests are throttled to one every 2.1 seconds. 429s and dropped connections
retry on the same backoff `jolpica_source` already uses. a missing required
endpoint raises, which the existing per-round handler in `build_dataset` turns
into a `skip {season} round {n}` line, and the lap coverage guard in
`fetch_data.py` still catches a run that fails outright.

## checks

- each column mapping, against trimmed payloads captured from the real api
- the status replay, over the full 2026 message vocabulary, including the
  missing race control case
- driver acronyms agreeing with jolpica driver codes, since `position_gap`
  merges laps against results on them
- a network-marked comparison of openf1 derived 2025 against the committed
  fastf1 2025 parquet: lap counts per round, median lap time difference,
  stint boundaries and the set of hazard laps. not part of the default test
  run.
