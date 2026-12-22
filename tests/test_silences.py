"""Tests for build_silences: which stretches without a read are reported, and how they join.

The recording's phases decide what is dark, so each case places reads relative to the
experiment start, which is the dark onset, and keeps a second animal reading throughout.
"""

import datetime as dt

import polars as pl
import strategies

from deepecohab.core.data_model import AnalysisParams, Boundary
from deepecohab.core.recording_pipeline import build_silences

DAYS = 4


def silences(hours: list[float], boundaries: list[tuple[float, float]] = ()) -> list[tuple]:
	"""Animal A's silences when read at ``hours``: ``(start, end, duration, reads, to_end)``."""
	recording = strategies.analysis_recording(
		animal_ids=["A", "B"],
		start="2023-05-24 00:00:00",
		finish="2023-05-28 00:00:00",
		phases={"dark_phase": dt.time(0), "light_phase": dt.time(12)},
		start_from="dark_phase",
		end_with="light_phase",
	)
	start = recording.timeline.local_span[0]

	def at(hour: float) -> dt.datetime:
		return start + dt.timedelta(hours=hour)

	recording.boundaries = [
		Boundary(start=at(a), end=at(b), kind="observed_record_gap") for a, b in boundaries
	]
	steady = [h / 2 for h in range(DAYS * 48 - 1) if not any(a < h / 2 < b for a, b in boundaries)]
	reads = [("A", hour) for hour in hours] + [("B", hour) for hour in steady]
	recording.data = pl.LazyFrame(
		{
			"datetime": [at(hour) for _, hour in reads],
			"antenna": ["1"] * len(reads),
			"time_under": [dt.timedelta(seconds=1)] * len(reads),
			"animal_id": [animal for animal, _ in reads],
			"inserted": [False] * len(reads),
		},
		schema=recording.data_schema,
	)
	result = build_silences(recording, AnalysisParams()).collect()
	assert set(result["animal_id"].cast(pl.String)) <= {"A"}
	hour = dt.timedelta(hours=1)
	return [
		(
			(row["start"] - start) / hour,
			(row["end"] - start) / hour,
			row["duration"] / hour,
			row["reads"],
			row["to_end"],
		)
		for row in result.iter_rows(named=True)
	]


def every(first: float, last: float) -> list[float]:
	return [first + n / 2 for n in range(int((last - first) * 2) + 1)]


END = DAYS * 24 - 1.0


def test_an_animal_never_read_again_is_silent_to_the_last_read_of_the_cohort():
	assert silences(every(0, 30)) == [(30, END, END - 30, 0, True)]


def test_an_animal_read_again_is_silent_until_then():
	assert silences(every(0, 30) + every(50, END)) == [(30, 50, 20, 0, False)]


def test_an_animal_never_read_is_silent_throughout():
	assert silences([]) == [(0, END, END, 0, True)]


def test_sleeping_through_a_light_phase_is_not_a_silence():
	"""Dark runs hours 24 to 36, so 34 to 48 is 14 h with only 2 of them dark."""
	assert silences(every(0, 34) + every(48, END)) == []


def test_a_recording_gap_is_not_silence():
	assert silences(every(0, 24) + every(42, END), [(26, 40)]) == []


def test_stray_reads_do_not_split_a_silence():
	assert silences([*every(0, 24), 44, 44.1, 44.2, *every(64, END)]) == [(24, 64, 40, 3, False)]


def test_real_activity_does():
	assert len(silences([*every(0, 24), *every(44, 56), *every(74, END)])) == 2
