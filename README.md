# Vibration Trend Classifier

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Ngntier/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Ngntier/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

**Vibration trend classification and onset estimation.** A single-file Python 3.13
standard-library program that reads an irregularly sampled vibration series
(`timestamps` + `values`) and classifies its underlying trend —
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data` — and estimates the onset of any change.

It works in log-amplitude space, splits off the very low "inactive floor"
readings that log during idle periods, tracks the baseline with a robust
rolling 70th-percentile level (immune to isolated sensor glitches, restart
transients, and alternating operating levels), and applies the competition's
confirmation rules (at least 15 active readings spanning 14 days; a confirmed
change needs 6 readings before onset spanning 10 days and 7 at/after onset
spanning 14 days) plus rule C for unconfirmed departures at the very end.

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

Each `*.in` file produces a matching `*.out` file with one JSON line:
`{"label": "...", "onset_time": <number or null>}`. Deterministic, no
network, well under the 1.2 s per-case cap.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
