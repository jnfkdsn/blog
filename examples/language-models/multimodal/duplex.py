"""Time-division control and a playout queue. Times are assumptions, never timings."""

from dataclasses import dataclass


def partition(starts, width=1000):
    # Half-open bins of token start times. No inference of speech duration from text length.
    groups = {}
    for token, ms in starts:
        groups.setdefault(ms // width, []).append(token)
    return groups


@dataclass
class Control:
    ended: bool = True

    def step(self, choices):
        # Selected transitions of MiniCPMODuplex in explicit mode, no forced listen.
        fed = []
        for token in choices:
            if token == "listen" and not self.ended:
                token = "tts_bos"
            fed.append(token)
            if token in ("chunk_eos", "chunk_tts_eos", "listen"):
                return fed, self.ended
            self.ended = token == "turn_eos"
        raise ValueError("Trace needs a chunk terminator")


def resume(new_input):
    # Force the candidate to "listen" in both cases to isolate which scores were read.
    c = Control(ended=False)
    pending = "old"
    # Early return with break set. No decoding and no change of the internal turn.
    returned_end = True
    print("break: returned end", returned_end, "internal end", c.ended, "pending", pending)
    if new_input:
        pending = None
        pending = "new"  # stand-in for the result of feeding the next microphone chunk
    used, pending = pending, None
    fed, ended = c.step(["listen", "chunk_eos"])
    print("prefill", new_input, "read", used, "fed", fed, "pending", pending)
    assert not ended and fed == ["tts_bos", "chunk_eos"]
    return used


def microphone():
    # 16 kHz. Centered windows with 200 samples of right context.
    def stable(length):
        return max(0, (length - 200) // 160 + 1)

    target = 1035 * 16
    aligned = (target // 160) * 160
    assert (stable(16000), stable(aligned)) == (99, 102)
    print("complete right windows", stable(16000), stable(aligned))
    buffer = []
    for index in range(2):
        start = 16000 * index + 1
        buffer.extend(range(start, start + 16000))
        if index == 0 and len(buffer) < target:
            buffer = [0] * (target - len(buffer)) + buffer
        count = aligned if index == 0 else 16000
        chunk, buffer = buffer[:count], buffer[count:]
        print(
            "zero padding",
            chunk.count(0),
            "samples",
            chunk[chunk.count(0)],
            chunk[-1],
            "carry",
            buffer[0],
            buffer[-1],
        )
        assert len(buffer) == 80
        assert chunk[-1] == start + 15919
        if index == 1:
            assert chunk[0] == 15921


def queue(arrivals, duration, next_chunk=1000):
    finish = 0
    ahead = []
    for i, (ready, amount) in enumerate(zip(arrivals, duration, strict=True)):
        finish = max(ready, finish) + amount
        ahead.append(max(0, finish - (i + 1) * next_chunk))
    return ahead


if __name__ == "__main__":
    microphone()
    print(
        "start-time bins",
        partition([("甲", 100), ("乙", 990), ("丙", 1000), ("丁", 1050)]),
    )
    c = Control()
    for tokens in (
        ["listen"],
        ["speak", "A", "chunk_eos"],
        ["listen", "chunk_eos"],
        ["speak", "B", "turn_eos", "chunk_eos"],
        ["listen"],
    ):
        print("choices", tokens, "fed/ended", c.step(tokens))
    assert [resume(False), resume(True)] == ["old", "new"]
    print("backlog ms", queue([0, 1000, 2000], [1300, 1100, 800]))
    assert queue([0, 1000, 2000], [1300, 1100, 800]) == [300, 400, 200]
    # An event occurs while playing. Model and transport reach a stop decision at 1120.
    event, edge, decision = 230, 1000, 1120
    committed, queued = 40, 360
    for cancellable in [False, True]:
        last = decision + committed + (0 if cancellable else queued)
        print(
            "can flush",
            cancellable,
            "until observed",
            edge - event,
            "end of old audio",
            last,
            "delay from interruption",
            last - event,
        )
