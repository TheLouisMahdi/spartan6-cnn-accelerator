"""Session-local eyelid calibration and capture-time ocular measurements."""
from collections import deque
from itertools import pairwise
from math import expm1
from statistics import median

from capture import supported_closures

WINDOW_MS = 60_000
MAX_GAP_MS = 250
MIN_SLOW_CLOSURE_MS = 400
MIN_COVERAGE = 0.70
REFERENCE_SAMPLES = 6
SESSION_GAP_MS = 2500


class FatigueTrend:
    def __init__(self, policy):
        self.policy = policy
        self.reset()

    def reset(self):
        self.value = None
        self.previous = None

    def update(self, stamp, sample):
        if sample is None:
            self.previous = None
            return None
        if self.value is None:
            self.value = sample
        if self.previous is not None and 0 < stamp - self.previous <= MAX_GAP_MS:
            seconds = (stamp - self.previous) / 1000
            rising = sample >= self.value
            direction = "rise" if rising else "fall"
            tau = self.policy[f"trend_{direction}_seconds"]
            change = (sample - self.value) * -expm1(-seconds / tau)
            limit = self.policy[f"trend_{direction}_pp_per_second"] * seconds / 100
            self.value += max(-limit, min(limit, change))
        self.previous = stamp
        return self.value


class ExhibitionFatigue:
    def __init__(self, policy):
        self.policy = policy
        self.last_visible = None
        self.high_since = None
        self.clear_since = None
        self.fatigued = False

    def update(self, stamp, visible, summary, closure_ms):
        gap = stamp - self.last_visible if self.last_visible is not None else float("inf")
        if not visible or gap > MAX_GAP_MS:
            self.high_since = self.clear_since = None
        if gap > SESSION_GAP_MS:
            self.fatigued = False
        if not visible:
            return "UNAVAILABLE"
        self.last_visible = stamp
        policy = self.policy
        coverage = summary["coverage_fraction"] or 0
        observed = summary["observed_ms"]
        fraction = summary["closed_fraction"]
        ready = coverage >= policy["minimum_coverage"] and observed >= policy["ready_ms"]
        high = (ready and observed >= policy["fraction_min_observed_ms"]
                and fraction >= policy["enter_closed_fraction"])
        clear = ready and fraction <= policy["clear_closed_fraction"] and closure_ms < MIN_SLOW_CLOSURE_MS
        if high and self.high_since is None:
            self.high_since = stamp
        elif not high:
            self.high_since = None
        if clear and self.clear_since is None:
            self.clear_since = stamp
        elif not clear:
            self.clear_since = None

        repeated = self.high_since is not None and stamp - self.high_since >= policy["enter_confirmation_ms"]
        if closure_ms >= policy["sustained_closure_ms"] or repeated:
            self.fatigued = True
        elif self.clear_since is not None and stamp - self.clear_since >= policy["clear_confirmation_ms"]:
            self.fatigued = False
        if self.fatigued:
            return "FATIGUED"
        return "NOT_FATIGUED" if ready else "ACQUIRING"

    def starts_new_session(self, stamp):
        return self.last_visible is not None and stamp - self.last_visible > SESSION_GAP_MS


def closure_metrics(samples, begin, end):
    """Return valid duration, P80 duration and integrated closure depth."""
    observed = p80 = mean = 0.0
    bout_ms = bout_p80 = bout_mean = 0.0
    for (start, depths), (stop, following) in pairwise(samples):
        duration = stop - start
        valid = depths is not None and following is not None and 0 < duration <= MAX_GAP_MS
        deep = valid and min(depths) >= 0.8
        if not deep:
            if bout_ms >= MIN_SLOW_CLOSURE_MS:
                p80 += bout_p80
                mean += bout_mean
            bout_ms = bout_p80 = bout_mean = 0.0
        if not valid:
            continue
        elapsed = max(0, min(end, stop) - max(begin, start))
        observed += elapsed
        depth_total = sum(depths) / 2 * elapsed
        if deep:
            bout_ms += duration
            bout_p80 += elapsed
            bout_mean += depth_total
        else:
            mean += depth_total
    if bout_ms >= MIN_SLOW_CLOSURE_MS:
        p80 += bout_p80
        mean += bout_mean
    return observed, p80, mean


class LiveAperture:
    def __init__(self):
        self.open_samples = [deque(maxlen=REFERENCE_SAMPLES) for _ in range(2)]
        self.closed_samples = [deque(maxlen=REFERENCE_SAMPLES) for _ in range(2)]
        self.references = [None, None]
        self.samples = deque()
        self.first = None
        self.last_seen = None

    def update(self, stamp, readings, states):
        visible = all(reading is not None for reading in readings) and "UNAVAILABLE" not in states
        if self.last_seen is not None and stamp - self.last_seen > SESSION_GAP_MS:
            self.__init__()
        if visible:
            self.last_seen = stamp
            if self.first is None:
                self.first = stamp
            confirmations = supported_closures(readings)
            for side, ((aperture, blink), state, confirms) in enumerate(zip(readings, states, confirmations)):
                if self.references[side] is not None:
                    continue
                if state == "OPEN" and blink < .25:
                    self.open_samples[side].append(aperture)
                if state == "CLOSED" and confirms:
                    self.closed_samples[side].append(aperture)
                low, high = self.closed_samples[side], self.open_samples[side]
                if len(low) == len(high) == REFERENCE_SAMPLES:
                    closed, opened = median(low), median(high)
                    if opened - closed >= .035:
                        self.references[side] = (closed, opened)
        self.samples.append((stamp, tuple(r[0] for r in readings) if visible else None))
        begin = stamp - WINDOW_MS
        # Retain enough history to classify slow closures that straddle the window start.
        while len(self.samples) > 1 and self.samples[1][0] < begin - MIN_SLOW_CLOSURE_MS:
            self.samples.popleft()
        result = dict(perclos=None, fatigue_index=None, ocular_status="Calibrating eyes")
        if any(reference is None for reference in self.references):
            return result
        if stamp - self.first < WINDOW_MS:
            return dict(result, ocular_status="Building 60 s window")
        if not visible:
            return dict(result, ocular_status="Eyes out of view")

        def depths(raw):
            return tuple(max(0., min(1., (opened - value) / (opened - closed)))
                         for value, (closed, opened) in zip(raw, self.references))

        calibrated = ((time, depths(raw) if raw is not None else None) for time, raw in self.samples)
        observed, p80, mean = closure_metrics(calibrated, begin, stamp)
        if observed < WINDOW_MS * MIN_COVERAGE:
            return dict(result, ocular_status="Low eye visibility")
        return dict(perclos=p80 / observed, fatigue_index=mean / observed, ocular_status="")
