"""Simulator-independent acquisition clock and bounded image delivery queue."""
import math
import torch


class CaptureClock:
    def __init__(self, period, phase=0.0):
        if not math.isfinite(period) or period <= 0 or not 0 <= phase < period:
            raise ValueError("Invalid capture period/phase")
        self.period, self.phase = period, phase
        self.now, self.frames = 0.0, 0
        self.next_time = period-phase

    def tick(self, dt):
        if not 0 < dt <= self.period:
            raise ValueError("Physics step must not exceed camera period")
        self.now += dt
        if self.now+1e-9 < self.next_time:
            return False
        self.frames += 1
        self.next_time = (self.frames+1)*self.period-self.phase
        return True


class DepthDelivery:
    """Latest arrived frame, with capture timestamps (never regress in time).

    Assumed delay range is sampled per environment/reset; jitter and drops per
    frame. Reset seeds a fresh image immediately, clearing all old queued data.
    """
    def __init__(self, initial, now, period, delay_range, jitter, drop_prob):
        low, high = delay_range
        if not all(math.isfinite(v) for v in (low, high, jitter, drop_prob)) or not 0 <= low <= high or jitter < 0 or not 0 <= drop_prob <= 1:
            raise ValueError("Invalid depth delivery settings")
        self.low, self.high, self.jitter, self.drop_prob = low, high, jitter, drop_prob
        self.capacity = math.ceil((high+jitter)/period)+2
        self.images = initial.new_empty((self.capacity, *initial.shape))
        n = initial.shape[0]
        self.captured = torch.full((self.capacity,n), -torch.inf, device=initial.device, dtype=torch.float64)
        self.ready = self.captured.clone()
        self.write = torch.zeros(n, device=initial.device, dtype=torch.long)
        self.base_delay = initial.new_empty(n)
        self.image = initial.clone()
        self.timestamp = torch.full((n,), now, device=initial.device, dtype=torch.float64)
        self.ids = torch.arange(n, device=initial.device)
        self.reset(self.ids, initial, now)

    def reset(self, ids, image, now):
        self.captured[:,ids] = -torch.inf
        self.ready[:,ids] = -torch.inf
        self.write[ids] = 0
        self.base_delay[ids] = torch.empty(len(ids),device=image.device).uniform_(self.low,self.high)
        self.image[ids] = image
        self.timestamp[ids] = now

    def push(self, ids, image, now):
        slots = self.write[ids]
        self.images[slots, ids] = image
        delay = (self.base_delay[ids] + torch.empty(len(ids),device=image.device).uniform_(-self.jitter,self.jitter)).clamp_min(0)
        ready = now+delay.double()
        if self.drop_prob:
            ready = torch.where(torch.rand(len(ids),device=image.device)<self.drop_prob, torch.inf, ready)
        self.ready[slots,ids] = ready
        self.captured[slots,ids] = now
        self.write[ids] = (slots+1)%self.capacity

    def read(self, now):
        eligible = (self.ready <= now+1e-9) & (self.captured > self.timestamp[None,:])
        newest, slot = torch.where(eligible, self.captured, -torch.inf).max(dim=0)
        update = torch.isfinite(newest)
        ids = self.ids[update]
        self.image[ids] = self.images[slot[update],ids]
        self.timestamp[ids] = newest[update]
        return self.image


class TappedDepthHistory:
    """History of delivered images at control times, not a camera-frame FIFO."""

    def __init__(self, image, timestamp, taps=(12, 6, 2, 0)):
        taps = tuple(taps)
        if len(taps) != 4 or taps[-1] != 0 or any(
            type(t) is not int or t < 0 for t in taps
        ) or any(a <= b for a, b in zip(taps, taps[1:])):
            raise ValueError("Expected four descending integer control-step offsets ending at 0.")
        self.length = taps[0] + 1
        self.taps = torch.tensor(taps, device=image.device)
        self.cursor = 0
        self.images = image[:, None].expand(-1, self.length, -1, -1).clone()
        self.timestamps = timestamp[:, None].expand(-1, self.length).clone()
        self._view = None

    def reset(self, ids, image, timestamp):
        self.images[ids] = image[:, None]
        self.timestamps[ids] = timestamp[:, None]
        self._view = None

    def append(self, image, timestamp):
        self.cursor = (self.cursor + 1) % self.length
        self.images[:, self.cursor] = image
        self.timestamps[:, self.cursor] = timestamp
        self._view = None

    def read(self):
        if self._view is None:
            indices = (self.cursor - self.taps) % self.length
            self._view = (self.images.index_select(1, indices), self.timestamps.index_select(1, indices))
        return self._view
