# History window comparison at H = 1,000 · Proposal section 2

![Coverage and singleton transitions](window_sweep_h1000.png)


From `phase2/`, run `python3 -m src.window_sweep` to generate both CSVs with
the standard library. The optional command `python3 -m src.plot_window_sweep`
rebuilds the [figure](window_sweep_h1000.png) with Matplotlib
(tested with version 3.10.7).

We varied W from 5,000 to 100,000 in steps of 5,000. Each comparison uses
the same 3,554 decisions, 56,864 candidate rows and 2,721 positive labels.
We required 100,000 requests before each decision and 1,000 after it inside
training. That excludes early decisions from the original pilot, so the
10,000-window singleton share is 56.75% here and 56.73% in the pilot.
Counts refer to candidate rows. An object can appear in more than one decision.

- [All candidates](window_sweep_h1000.csv) reports coverage by W.
  One observation makes a singleton. Two give a last gap. Three give two
  gaps, enough to compare a minimum, maximum, mean and dispersion. Four
  gaps require five observations. All windows here have zero missing histories.
  Even using the whole trace prefix up to each decision, 24.76% of these
  rows have just one recorded observation.
- [Singletons at W = 10,000](singletons_w10000_h1000.csv) follows the
  same 32,270 rows as W grows. Of those, 643 returned within H. At W = 100,000,
  13,570 gained a gap, including 524 of the 643 positives. The observed return
  rate was 3.86% among rows that gained a gap and 0.64% among the rest.
  A blank percentage indicates an empty denominator.

At W = 50,000, a last gap is available for 93.31% of all positive rows.
Doubling W adds 63 more positive rows with a gap, raising coverage to 95.63%.
These are descriptive training statistics. Compare validation miss rate and
history storage before choosing a window for the cache.
