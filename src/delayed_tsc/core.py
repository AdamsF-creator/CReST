"""Simulator-free, immutable controller inputs and timestamped messages."""
from dataclasses import dataclass
import heapq
import random
from bisect import bisect_right


def trim_message_history(history, latest_sample):
    """Keep the newest predecessor at s-10 and all newer received samples."""
    pos=bisect_right(history,(latest_sample-10,10**18))-1
    if pos>0:
        del history[:pos]


@dataclass(frozen=True)
class Message:
    road: str
    sequence: int
    sampled_at: int
    sent_at: int
    arrived_at: int
    departed: int
    phase: int
    phase_elapsed: int
    detector_queues: tuple


class Channel:
    def __init__(self, delay_min, delay_max, seed):
        self.minimum, self.maximum = delay_min, delay_max
        self.rng = random.Random(seed)
        self.pending, self.cache = [], {}
        self.sequence = self.rejected = self.delivered = 0

    def send(self, road, now, departed, phase, elapsed, queues):
        self.sequence += 1
        delay = self.rng.randint(self.minimum, self.maximum)
        message = Message(road, self.sequence, now, now, now + delay, departed, phase, elapsed, tuple(queues))
        heapq.heappush(self.pending, (message.arrived_at, message.sequence, message))
        return message

    def deliver(self, now):
        delivered = []
        while self.pending and self.pending[0][0] <= now:
            _, _, message = heapq.heappop(self.pending)
            old = self.cache.get(message.road)
            accepted = old is None or (message.sampled_at, message.sequence) > (old.sampled_at, old.sequence)
            if accepted:
                self.cache[message.road] = message
                self.delivered += 1
            else:
                self.rejected += 1
            delivered.append((message, accepted))
        return delivered


@dataclass(frozen=True)
class Outgoing:
    road: str
    capacity: int
    entered_now: int
    entered_at_sample: int | None
    message: Message | None
    entrance_stopped: bool
    external_sink: bool
    previous_message: Message | None = None
    entrance_lane_queues: tuple = ()  # stopped cars per receiving lane inside local 20m camera zone
    entrance_history: tuple = ()  # (absolute local sample time, per-lane counts), past 10/20s only


@dataclass(frozen=True)
class View:
    time: int
    intersection: str
    phase: int
    phase_elapsed: int
    queues: tuple  # (lane ID, stopline detector count, consecutive demanded red seconds)
    outgoing: tuple
    background: tuple = ()  # local (lane ID, destination road, detected queue) right turns
    running_queues: tuple = ()  # optional local (lane ID, approaching running count in 100m) for advanced_mp


def estimated_count(item, method, now=None):
    if item.external_sink or method == 'local_only':
        return 0
    if item.message is None:
        return item.capacity  # unknown is not zero vehicles
    if method == 'cache':
        assert item.entered_at_sample is not None
        return max(0, item.entered_at_sample - item.message.departed)
    if method == 'ledger':
        return max(0, item.entered_now - item.message.departed)
    if method in ('crest_linear','crest_gru'):
        from .crest import linear_occupancy, gru_occupancy
        assert now is not None
        return (gru_occupancy if method=='crest_gru' else linear_occupancy)(item, now)
    raise ValueError(method)


def choose(view, phase_movements, method):
    queues = {lane: (count, red) for lane, count, red in view.queues}
    outgoing = {item.road: item for item in view.outgoing}
    scores, starvation = {}, {}
    for phase, movements in phase_movements.items():
        score, oldest = 0.0, 0
        for lane, road in movements:
            demand, red = queues[lane]
            item = outgoing[road]
            count = estimated_count(item, method, view.time)
            space_fraction = max(0.0, 1.0 - count / item.capacity) if item.capacity else 0.0
            if item.external_sink:
                space_fraction = 1.0
            if item.entrance_stopped:
                space_fraction *= 0.1
            score += min(demand, 15.0) * space_fraction
            if demand:
                oldest = max(oldest, red)
        scores[phase], starvation[phase] = score, oldest
    priorities = [p for p in scores if starvation[p] >= 120]
    candidates = priorities or list(scores)
    selected = max(candidates, key=lambda p: (starvation[p] if priorities else 0,
                                              scores[p], p == view.phase, -p))
    return selected, scores
