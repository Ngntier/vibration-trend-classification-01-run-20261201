"""Vibration trend classifier (make.fun program/v1, Python 3.13 stdlib only).

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input) with
keys "timestamps" and "values", writes one JSON line per matching .out file in
MAKEFUN_OUTPUT_DIR (default /output) with keys "label" and "onset_time".

Method (all in log10 amplitude, so multiplicative changes are additive):
  1. Split off a very low "inactive floor" cluster, if one exists: the largest
     gap in the sorted log values, accepted only when the lower cluster sits
     far below the upper one (median ratio < 0.12) and the gap is wide
     (> 0.30 dex).  A real pre-step baseline is far too close to the upper
     level to qualify, while floor readings logged during idle periods are
     orders of magnitude below it.  A split is also rejected when it looks
     like a big step: cleanly time-separated clusters with a large upper
     cluster.  It is accepted when the active readings are a minority with
     a short span (a late start) or the clusters interleave in time.
  2. Rules A/B: fewer than 15 active readings, or active span < 14 days, is
     insufficient_data regardless of shape.
  3. A robust local level series: a trailing window (10 days, at least 15
     readings) whose level is the upper cluster's median when the window's
     log values split into two clusters, else the 60th percentile.  This
     tracks the upper operating level when a series alternates between two
     operating levels, and ignores isolated glitches and brief restart
     transients.  The series starts only once the window is full, so early
     small-sample levels cannot fake a change.
  4. Change detection: for each level point, the jump between the median
     level in the 12 days before and the 12 days after, plus a peak jump
     (80th percentile of the next 8 days) so a short spike is not diluted
     by the 12-day median.  The biggest jump among points that could
     confirm a change (6 readings before spanning 10 days, 7 at/after
     spanning 14 days) must clear a noise-adaptive threshold; the anchor is
     the first such point whose level also stays high (peak within 21 days).
     This separates real changes from slow baseline drift, which only ever
     produces small local jumps.
  5. Shape: the level at the end of the series decides spike_recovery
     (back near baseline) versus step/rise; a rise keeps climbing through
     the last 40% of the post-onset span (raw readings), a step has
     plateaued.  A spike must be a real multi-day episode (3+ readings
     spanning 2+ days) that does not recur (a recurring elevation is a
     cycle or an operating level, not a spike).
  6. Onset: for a step or spike, walk back from the first level point
     that crosses the midpoint between pre-change and peak levels (the
     jump statistic anticipates a change by up to 12 days, so the anchor
     itself is too early); for a rise, the earliest of three estimates
     (level-line and raw-line extrapolations back to the pre-change
     level, and a two-line breakpoint) -- a rise is gradual, so any one
     estimator lags or overshoots on some shapes.
  7. With no confirmed change, a small spike is still caught by a raw
     scan for a run of elevated readings that later recovers; otherwise a
     clear upward departure only at the very end with 2-5 elevated
     readings is rule C -> insufficient_data, judged against the local
     level just before the tail (a slowly drifting baseline is no_change);
     a lone glitch or a rise-then-decay transient is no_change.
"""
import bisect
import json
import math
import os
import statistics


def pct(sorted_vals, q):
    """Quantile of an already sorted list (linear interpolation)."""
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def med(vals):
    return statistics.median(vals)


def floor_threshold(t, y):
    """Log10 threshold separating inactive floor readings, or None.

    The largest gap in the sorted log values is a floor split only when the
    lower cluster sits far below the upper one and the gap is wide; a genuine
    step's lower cluster is far too close to the upper one to qualify.  A
    split that looks like a big step (cleanly time-separated clusters with
    a large upper cluster) is rejected; it is accepted when the active
    readings are a minority with a short span, or the clusters interleave.
    """
    n = len(y)
    s = sorted(y)
    gap, gi = 0.0, -1
    for i in range(n - 1):
        g = s[i + 1] - s[i]
        if g > gap:
            gap, gi = g, i
    if gi < 0 or gap <= 0.30:
        return None
    lower, upper = s[:gi + 1], s[gi + 1:]
    if len(lower) < 2 or len(upper) < 6:
        return None
    mid = 0.5 * (s[gi] + s[gi + 1])
    if 10.0 ** (med(lower) - med(upper)) >= 0.12:
        return None
    span = t[-1] - t[0]
    if span <= 0.0:
        return mid
    lo_t = [t[i] for i in range(n) if y[i] <= mid]
    up_t = [t[i] for i in range(n) if y[i] > mid]
    overlap = min(max(lo_t), max(up_t)) - max(min(lo_t), min(up_t))
    interleave = overlap > 0.10 * span
    minority_short = (len(upper) < 0.30 * n
                      and (up_t[-1] - up_t[0]) < 0.50 * span)
    if interleave or minority_short:
        return mid
    return None


def level_of(win):
    """Robust level of one window of log values.

    When the values split into two clusters with a wide gap, the upper
    cluster's median is the operating level (the lower one is a second
    operating level or a transient); otherwise the 60th percentile, which
    still tracks the upper level of a two-level mix while ignoring a
    minority of glitch or transient readings.
    """
    s = sorted(win)
    if len(s) >= 6:
        gap, gi = 0.0, -1
        for i in range(len(s) - 1):
            g = s[i + 1] - s[i]
            if g > gap:
                gap, gi = g, i
        upper = s[gi + 1:]
        if gap > 0.25 and len(upper) >= max(3, len(s) // 4):
            return med(upper)
    return pct(s, 0.60)


def local_levels(ta, ya):
    """Robust local level at (decimated) evaluation points.

    Trailing window: readings in the last 10 days, extended back to at
    least 15 readings, capped at 121 (strided) so dense series stay fast.
    The series starts only once the window is full, so the first levels
    are not small-sample artefacts.
    """
    m = len(ta)
    stride = max(1, m // 800)
    start = min(14, max(0, m // 4))
    idxs = list(range(start, m, stride))
    if idxs[-1] != m - 1:
        idxs.append(m - 1)
    lt, lv = [], []
    for i in idxs:
        t0 = ta[i]
        lo = bisect.bisect_left(ta, t0 - 10.0, 0, i + 1)
        if i - lo + 1 < 15:
            lo = max(0, i - 14)
        cnt = i - lo + 1
        if cnt > 121:
            step = (cnt + 120) // 121
            win = ya[lo:i + 1:step]
        else:
            win = ya[lo:i + 1]
        lv.append(level_of(win))
        lt.append(t0)
    return lt, lv


def noise_sd(lt, lv):
    """Robust SD of the level series from first differences (MAD based)."""
    d = [lv[i + 1] - lv[i] for i in range(len(lv) - 1)
         if lt[i + 1] - lt[i] < 21.0]
    if len(d) < 3:
        d = [lv[i + 1] - lv[i] for i in range(len(lv) - 1)]
    if not d:
        return 0.005
    c = med(d)
    mad = med([abs(x - c) for x in d])
    return max(1.4826 * mad / math.sqrt(2.0), 0.002)


def linfit(xs, ys):
    """Least-squares slope of ys on xs (0 when degenerate)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def sse_line(xs, ys):
    """Residual sum of squares of the least-squares line, and its slope."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return sum((y - my) ** 2 for y in ys), 0.0
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return sum((y - (my + sl * (x - mx))) ** 2 for x, y in zip(xs, ys)), sl


def episodes(ta, ya, thr):
    """Maximal runs of consecutive readings above thr: [(i, j)] inclusive."""
    m = len(ta)
    out = []
    i = 0
    while i < m:
        if ya[i] > thr:
            j = i
            while j + 1 < m and ya[j + 1] > thr:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def merged_episodes(ta, ya, thr, gap=2.0):
    """Episodes above thr, merging ones separated by less than `gap` days.

    A noisy spike's readings dip below the threshold mid-spike, fragmenting
    it into several short episodes; merging recovers the real episode.
    Returns [(first_i, last_j, count)] with count the number of readings
    above thr inside the merged range.
    """
    out = []
    for a, b in episodes(ta, ya, thr):
        if out and ta[a] - ta[out[-1][1]] < gap:
            pa, pb, pc = out[-1]
            out[-1] = (pa, b, pc + (b - a + 1))
        else:
            out.append((a, b, b - a + 1))
    return out


def walkback(ta, ya, start_i, wthr, earliest):
    """Walk back from reading index start_i while the readings are above
    wthr; a single dip below is treated as noise (two consecutive dips
    end the walk).  Returns the onset midpoint, or ta[0]."""
    j = start_i
    while j > 1 and ta[j] >= earliest:
        if ya[j - 1] <= wthr and ya[j - 2] <= wthr:
            break
        j -= 1
    return 0.5 * (ta[j - 1] + ta[j]) if j > 0 else ta[0]


def raw_spike(ta, ya, sdl):
    """A small/short spike the level jump missed: a run of elevated raw
    readings that later recovers.  Returns (label, onset) or None."""
    m = len(ta)
    thresh = max(0.05, min(0.10, 4.0 * sdl))
    b0 = med(ya[:max(3, m // 4)])
    for i in range(3, m):
        pre = med(ya[max(0, i - 12):i])
        if ya[i] <= pre + thresh:
            continue
        j = i
        while j + 1 < m and ya[j + 1] > pre + thresh:
            j += 1
        cnt = j - i + 1
        span = ta[j] - ta[i]
        # a spike is multi-reading and multi-day, but a densely sampled
        # one can span barely over a day; a brief transient is 1-3 readings
        if not ((cnt >= 4 and span >= 1.0) or (cnt >= 3 and span >= 1.5)
                or (cnt >= 2 and span >= 1.0
                    and med(ya[i:j + 1]) - pre >= 0.15)):
            continue
        if med(ya[i:j + 1]) - pre < max(0.08, 2.0 * thresh):
            continue
        after = ya[j + 1:]
        if len(after) < 5 or ta[-1] - ta[j + 1] < 5.0:
            continue
        if med(after[:10]) > pre + thresh:
            continue
        # isolation: no similar elevation in the 40 days before the group
        iso_thr = b0 + max(0.10, 3.0 * thresh)
        other = [e for e in episodes(ta, ya, iso_thr)
                 if e[1] < i and ta[i] - ta[e[1]] < 40.0
                 and e[1] - e[0] + 1 >= 3
                 and ta[e[1]] - ta[e[0]] >= 2.0]
        if other:
            continue
        onset = 0.5 * (ta[i - 1] + ta[i]) if i > 0 else ta[0]
        if (i >= 6 and ta[i - 1] - ta[0] >= 10.0
                and m - i >= 7 and ta[-1] - onset >= 14.0):
            return "spike_recovery", onset
    return None


def tail_decision(ta, ya, lv, lt, sdl):
    """No confirmed change: rule C (late unconfirmed departure) or no_change.

    The tail is judged against the local level just before it, so a slowly
    drifting baseline is no_change rather than a late "change".
    """
    m = len(ta)
    last_t = ta[-1]
    pre = [ya[z] for z in range(m) if last_t - 30.0 <= ta[z] <= last_t - 8.0]
    if len(pre) < 3:
        pre = ya[max(0, m - 12):max(0, m - 3)]
    pre_level = med(pre) if pre else med(ya)
    thresh = max(0.05, min(0.10, 4.0 * sdl))
    if med(ya[-3:]) - pre_level < max(thresh, 0.06):
        return "no_change", None
    # start of the elevated tail: the first reading after the last pair of
    # two consecutive sub-threshold readings (a single dip is noise); the
    # tail is at most the last 30 days
    s = bisect.bisect_left(ta, last_t - 30.0)
    for p in range(m - 1, s, -1):
        if ya[p] <= pre_level + thresh and ya[p - 1] <= pre_level + thresh:
            s = p + 1
            break
    n_tail = m - s
    if n_tail <= 1:
        return "no_change", None
    if n_tail <= 5:
        tail = ya[s:]
        mx = max(tail)
        if tail.index(mx) < len(tail) - 1 and ya[-1] < mx - 0.4 * (mx - pre_level):
            return "no_change", None  # rose then decayed: a transient
        return "insufficient_data", None  # rule C: unconfirmed tail
    if ta[-1] - ta[s] < 14.0:
        return "insufficient_data", None  # late change, not confirmed
    tail_level = med(ya[s:])
    if tail_level - pre_level < max(thresh, 0.06):
        return "no_change", None
    onset = 0.5 * (ta[s - 1] + ta[s]) if s > 0 else ta[0]
    slope = linfit(ta[s:], ya[s:])
    if slope > 0.0 and slope * (ta[-1] - ta[s]) > max(0.06, 0.2 * (tail_level - pre_level)):
        return "sustained_rise", onset
    return "step_stable", onset


def step_onset(ta, ya, lt, lv, k, pre_level, peak, peak_raw=None):
    """Onset of a step/spike: walk back from the first level point that
    crosses the midpoint between pre-change and peak levels.

    The jump statistic anticipates a change by up to 12 days (its post
    window reaches ahead), so the anchor itself is too early; the level
    crossing is not, and the walk-back then finds the last baseline reading.
    A single dip below the threshold is treated as noise.  The walk-back
    threshold uses the raw peak (the level series dilutes a short spike,
    so a threshold based on it sits inside the baseline noise).
    """
    nlv = len(lv)
    m = len(ta)
    mid = pre_level + 0.5 * (peak - pre_level)
    cross = k
    for j in range(max(0, k - 10), nlv):
        if (lv[j] > mid and j + 2 < nlv
                and lv[j + 1] > mid and lv[j + 2] > mid):
            cross = j
            break
    else:
        for j in range(max(0, k - 10), nlv):
            if lv[j] > mid:
                cross = j
                break
    t_cross = lt[cross]
    pk = peak_raw if peak_raw is not None else peak
    wthr = pre_level + max(0.05, 0.20 * (pk - pre_level))
    i = bisect.bisect_left(ta, t_cross)
    if i >= m:
        i = m - 1
    return walkback(ta, ya, i, wthr, t_cross - 30.0)


def two_line_onset(ta, ya, t_anchor, wscale=1.0):
    """Breakpoint of a two-line (flat-ish then rising) fit to the raw
    readings around the anchor, or None.  A gradual rise has no sharp
    kink, so this is one of three rise-onset estimates, not the only one.
    """
    lo = bisect.bisect_left(ta, t_anchor - 30.0 * wscale)
    hi = bisect.bisect_right(ta, t_anchor + 15.0 * wscale)
    idx = list(range(lo, hi))
    if len(idx) > 150:
        step = (len(idx) + 149) // 150
        idx = idx[::step]
    xs = [ta[z] for z in idx]
    ys = [ya[z] for z in idx]
    n = len(xs)
    best = None
    for bi in range(3, n - 3):
        b = xs[bi]
        if b < t_anchor - 25.0 * wscale or b > t_anchor + 5.0 * wscale:
            continue
        s1, _ = sse_line(xs[:bi], ys[:bi])
        s2, sl2 = sse_line(xs[bi:], ys[bi:])
        if sl2 <= 0.002:
            continue
        sse = s1 + s2
        if best is None or sse < best[0]:
            best = (sse, b)
    return best[1] if best else None


def rise_onset(ta, ya, lt, lv, k, pre_level):
    """Onset of a gradual rise: the earliest of three estimates.

    The level-line extrapolation (straddling the anchor) and the raw-line
    extrapolation both lag on some shapes and overshoot on others, and the
    two-line breakpoint is late on gradual rises; the earliest of the three
    is closest to the true kink in practice.
    """
    nlv = len(lv)
    m = len(ta)
    t_anchor = lt[k]
    # fit windows scale with the series span: on a multi-year series a
    # 25-day window holds almost no rise signal, so widen it (a 90-day
    # series keeps the standard windows)
    wscale = max(1.0, (ta[-1] - ta[0]) / 90.0)
    win_back = 15.0 * wscale
    win_fwd = 10.0 * wscale
    cands = []
    a3 = max(0, k - 8)
    b3 = min(nlv, k + 10)
    if b3 - a3 >= 4:
        sl = linfit(lt[a3:b3], lv[a3:b3])
        if sl > 0.002:
            mx = sum(lt[a3:b3]) / (b3 - a3)
            my = sum(lv[a3:b3]) / (b3 - a3)
            cands.append((pre_level - (my - sl * mx)) / sl)
    rx = [ta[z] for z in range(m) if t_anchor - win_back <= ta[z] <= t_anchor + win_fwd]
    ry = [ya[z] for z in range(m) if t_anchor - win_back <= ta[z] <= t_anchor + win_fwd]
    if len(rx) >= 4:
        sl = linfit(rx, ry)
        if sl > 0.002:
            mx = sum(rx) / len(rx)
            my = sum(ry) / len(ry)
            cands.append((pre_level - (my - sl * mx)) / sl)
    bp = two_line_onset(ta, ya, t_anchor, wscale)
    if bp is not None:
        cands.append(bp)
    cands = [c for c in cands if ta[0] <= c <= t_anchor + 5.0]
    if not cands:
        return t_anchor
    return min(cands)


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    y = [math.log10(x) if x > 0 else -12.0 for x in v]
    thr = floor_threshold(t, y)
    act = [(t[i], y[i]) for i in range(n) if thr is None or y[i] > thr]
    ta = [a[0] for a in act]
    ya = [a[1] for a in act]
    m = len(ta)
    # Rules A / B take precedence regardless of shape.
    if m < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    lt, lv = local_levels(ta, ya)
    nlv = len(lv)
    if nlv < 8:
        return tail_decision(ta, ya, lv, lt, noise_sd(lt, lv))
    sdl = noise_sd(lt, lv)

    def valid(k):
        """Could a change at lt[k] be confirmed (6 pre / 10d, 7 post / 14d)?"""
        tk = lt[k]
        pc = bisect.bisect_left(ta, tk)
        if pc < 6 or m - pc < 7:
            return False
        if ta[pc - 1] - ta[0] < 10.0 or ta[-1] - tk < 14.0:
            return False
        return True

    # local jump: median level win_med days after minus win_med days
    # before, plus a peak jump (80th percentile of the next win_peak days)
    # so a short spike is not diluted by the median window.  A very slow
    # rise over a long series produces only a tiny 12-day jump, so if the
    # standard window finds nothing the search is retried with a window
    # scaled to the series span.
    def jump_anchor(win_med, win_peak, peak_win):
        jmps = []
        for k in range(nlv):
            tk = lt[k]
            a = bisect.bisect_left(lt, tk - win_med)
            b = bisect.bisect_left(lt, tk)
            c = bisect.bisect_left(lt, tk + win_med)
            pre = lv[a:b] or lv[max(0, k - 8):k]
            post = lv[b:c] or lv[k:min(nlv, k + 8)]
            j1 = med(post) - med(pre) if pre and post else 0.0
            c2 = bisect.bisect_left(lt, tk + win_peak)
            post2 = lv[b:c2]
            j2 = (pct(sorted(post2), 0.80) - med(pre)) if len(post2) >= 3 and pre else 0.0
            jmps.append(max(j1, j2))
        cand = [(jmps[k], k) for k in range(nlv) if valid(k)]
        if not cand:
            return 0.0, None
        bj, _ = max(cand)
        if bj < max(0.06, 4.0 * sdl):
            return bj, None
        for k in range(nlv):
            if not valid(k) or jmps[k] <= max(0.06, 0.5 * bj):
                continue
            tk = lt[k]
            a = bisect.bisect_left(lt, tk - 12.0)
            pre_level = med(lv[a:k]) if k > a else lv[0]
            pk = max(lv[j] for j in range(k, nlv) if lt[j] < tk + peak_win)
            if pk - pre_level > 0.5 * bj:
                return bj, (k, pre_level)
        return bj, None

    big_jump, anchor = jump_anchor(12.0, 8.0, 21.0)
    if anchor is None:
        span = ta[-1] - ta[0]
        # only for long series: on a short series a slow drift is not a
        # change, and a 12-day window already catches any real rise
        if span > 300.0:
            w_long = max(24.0, min(180.0, span / 10.0))
            big_jump, anchor = jump_anchor(w_long, w_long * 0.7,
                                           max(21.0, w_long))
    if anchor is None:
        return raw_spike(ta, ya, sdl) or tail_decision(ta, ya, lv, lt, sdl)
    k, pre_level = anchor
    t_anchor = lt[k]
    peak = max(lv[k:])
    end_level = med(lv[-max(3, min(10, nlv // 4)):])

    # spike vs step/rise: use the raw readings for the peak (the level
    # series dilutes a short spike, so its peak looks close to the
    # recovered level) as well as the level series itself
    post_raw = [ya[z] for z in range(m) if ta[z] >= t_anchor]
    pre_raw = [ya[z] for z in range(m) if t_anchor - 15.0 <= ta[z] < t_anchor]
    peak_raw = med(sorted(post_raw)[-3:]) if len(post_raw) >= 3 else max(post_raw)
    end_raw = med(ya[-10:])
    pre_raw_med = med(pre_raw) if pre_raw else pre_level
    raw_spike_test = end_raw <= pre_raw_med + 0.35 * (peak_raw - pre_raw_med)
    level_spike_test = end_level <= pre_level + 0.5 * (peak - pre_level)
    if raw_spike_test or level_spike_test:
        # candidate spike: the episode near the anchor must be a real
        # multi-reading elevation that recovers toward its own baseline
        # and does not recur (a recurring elevation is a cycle or an
        # operating level, not a spike).  The episode's own raw peak and
        # baseline are used, because a partial recovery sits above the
        # level-based midpoint threshold and would otherwise look like a
        # recurring episode.
        thr_e = pre_level + 0.5 * (peak - pre_level)
        eps = merged_episodes(ta, ya, thr_e)
        mine = None
        for e in eps:
            if ta[e[1]] >= t_anchor - 5.0 and ta[e[0]] <= t_anchor + 21.0:
                mine = e
                break
        ok_spike = False
        if mine is not None:
            ep_peak = max(ya[mine[0]:mine[1] + 1])
            ep_base = med(ya[max(0, mine[0] - 12):mine[0]]) if mine[0] > 0 else pre_level
            after = [ya[z] for z in range(mine[1] + 1, m)
                     if ta[z] <= ta[mine[1]] + 14.0]
            rec_level = med(after) if len(after) >= 3 else med(ya[-10:])
            recovered = rec_level <= ep_base + 0.35 * (ep_peak - ep_base)
            core_thr = ep_base + 0.5 * (ep_peak - ep_base)
            core = [z for z in range(mine[0], mine[1] + 1) if ya[z] > core_thr]
            core_cnt = len(core)
            core_span = ta[core[-1]] - ta[core[0]] if core_cnt >= 2 else 0.0
            size_ok = ((core_cnt >= 3 and core_span >= 1.0)
                       or (core_cnt >= 2 and core_span >= 0.5
                           and ep_peak >= ep_base + math.log10(1.8)))
            rec_thr = ep_base + 0.5 * (ep_peak - ep_base)
            others = [e for e in eps if e != mine
                      and max(ya[e[0]:e[1] + 1]) >= rec_thr]
            ok_spike = recovered and size_ok and not others
        if not ok_spike:
            return raw_spike(ta, ya, sdl) or tail_decision(ta, ya, lv, lt, sdl)
        label = "spike_recovery"
    else:
        # rise vs step: how long the raw readings take to go from the
        # midpoint to 90% of the raw peak -- a step gets there in days, a
        # rise takes weeks (the level series lags a step by ~15 days, so
        # a level-based transition is not evidence of a rise) -- or the
        # robust gain over the last 40% of the post span (a fast rise can
        # have a short transition but a large tail gain)
        mid = pre_level + 0.5 * (peak - pre_level)
        t_cross = t_anchor
        for z in range(m - 1):
            if (ta[z] >= t_anchor - 10.0 and ya[z] > mid
                    and ya[z + 1] > mid):
                t_cross = ta[z]
                break
        lvl90 = pre_raw_med + 0.9 * (end_raw - pre_raw_med)
        t90 = None
        for z in range(m - 2):
            if ta[z] >= t_cross and med(ya[z:z + 3]) >= lvl90:
                t90 = ta[z]
                break
        transition = (t90 - t_cross) if t90 is not None else 0.0
        post_span = ta[-1] - t_anchor
        cut = ta[-1] - 0.40 * post_span
        rx = [ta[z] for z in range(m) if ta[z] >= cut]
        ry = [ya[z] for z in range(m) if ta[z] >= cut]
        if len(rx) < 4 or rx[-1] - rx[0] < 5.0:
            rx = ta[-10:]
            ry = ya[-10:]
        n3 = max(1, len(rx) // 3)
        gain3 = med(ry[-n3:]) - med(ry[:n3])
        if transition > 16.0 or gain3 > max(0.05, 0.10 * (end_level - pre_level)):
            label = "sustained_rise"
        else:
            label = "step_stable"
    if label == "sustained_rise":
        onset = rise_onset(ta, ya, lt, lv, k, pre_level)
    else:
        onset = step_onset(ta, ya, lt, lv, k, pre_level, peak, peak_raw)
    onset = max(ta[0], min(onset, ta[-1]))
    # re-check confirmation with the refined onset
    pc = bisect.bisect_left(ta, onset)
    if not (pc >= 6 and ta[pc - 1] - ta[0] >= 10.0
            and m - pc >= 7 and ta[-1] - onset >= 14.0):
        return raw_spike(ta, ya, sdl) or tail_decision(ta, ya, lv, lt, sdl)
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label,
               "onset_time": None if onset is None else round(onset, 4)}
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
