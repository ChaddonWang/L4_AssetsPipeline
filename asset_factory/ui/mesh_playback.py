from dataclasses import dataclass


FADE_ANGLE = 18
MIN_FRAME_ANGLE = 90


@dataclass(frozen=True)
class MeshFrame:
    node_id: str
    name: str
    model: dict
    started: float
    finished: float
    features: object = None


@dataclass(frozen=True)
class MeshPlaying:
    frame: MeshFrame
    angle: float

    def ready(self, angle):
        return angle - self.angle >= FADE_ANGLE + MIN_FRAME_ANGLE


class MeshPlayback:
    def __init__(self, graph):
        self.ancestors = {}
        for node_id in graph.order():
            parents = graph.dependencies(node_id)
            self.ancestors[node_id] = set(parents).union(*(self.ancestors[parent] for parent in parents))
        self.pending = []
        self.lanes = [None, None]
        self.step_times = {}

    def related(self, first, second):
        return (first == second or first in self.ancestors[second]
                or second in self.ancestors[first])

    def available(self, angle, lane):
        return self.lanes[lane] is None or self.lanes[lane].ready(angle)

    def drained(self, angle):
        return not self.pending and all(self.available(angle, lane) for lane in range(len(self.lanes)))

    def overlaps(self, first, second):
        first_parents = self.ancestors[first.node_id]
        second_parents = self.ancestors[second.node_id]
        shared = first_parents & second_parents & self.step_times.keys()
        shared_finishes = (self.step_times[node_id][1] for node_id in shared)
        first_start = min(first.started, second.started)
        before_fork = max((end for end in shared_finishes if end <= first_start), default=0.)

        def intervals(frame, parents):
            yield frame.started, frame.finished
            for node_id in parents:
                if (window := self.step_times.get(node_id)) and before_fork <= window[1] <= frame.started:
                    yield window

        # Non-geometry steps can overlap even if the two final meshes finish in sequence.
        second_intervals = tuple(intervals(second, second_parents - first_parents))
        return any(max(start, other_start) < min(end, other_end)
                   for start, end in intervals(first, first_parents - second_parents)
                   for other_start, other_end in second_intervals)

    def destination(self, frame, angle):
        primary, secondary = self.lanes
        if primary is None:
            return 0, False
        related = [index for index, playing in enumerate(self.lanes)
                   if playing and self.related(frame.node_id, playing.frame.node_id)]
        if len(related) == 2:
            if all(self.available(angle, lane) for lane in related):
                return 0, True
            return None
        if related:
            lane = related[0]
        elif secondary is None:
            lane = 1 if self.overlaps(frame, primary.frame) else 0
        else:
            # More parallel branches than available panes share the least recently used lane.
            lane = min(range(len(self.lanes)), key=lambda index: self.lanes[index].angle)
        if self.available(angle, lane):
            return lane, False
        return None

    def advance(self, angle):
        if not any(self.available(angle, lane) for lane in range(len(self.lanes))):
            return set()
        waiting = []
        changed = set()
        for frame in self.pending:
            destination = self.destination(frame, angle)
            if destination is None or any(self.related(frame.node_id, older.node_id) for older in waiting):
                waiting.append(frame)
                continue
            lane, merge = destination
            if merge:
                self.lanes[1] = None
                changed.add(1)
            self.lanes[lane] = MeshPlaying(frame, angle)
            changed.add(lane)
        self.pending = waiting
        return changed
