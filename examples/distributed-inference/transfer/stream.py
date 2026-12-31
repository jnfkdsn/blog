"""A finite receptive field. 100 audio frames/s, 25 video frames/s."""
def encode(signal, start, stop):
    # Zero padding is valid only at actual recording boundaries.
    def at(i):
        return signal[i] if 0 <= i < len(signal) else 0
    return [at(i-1) + 2*at(i) + at(i+1) for i in range(start, stop)]


if __name__ == "__main__":
    audio = list(range(1, 17))
    split = 8
    ref = encode(audio, 0, len(audio))
    naive = encode(audio[:split], 0, split) + encode(audio[split:], 0, len(audio)-split)
    left = encode(audio[:split+1], 0, split)
    right = encode(audio[split-1:], 1, len(audio)-split+1)
    assert ref == left + right
    print("boundary", ref[7:9], naive[7:9])
    # Correct overlap, but independent tests of the stride's phase.
    for cut in (7, 8):
        interior = encode(audio[cut-1:], 1, len(audio)-cut+1)
        assert interior == ref[cut:]
        centers = list(range(cut + (-cut) % 2, len(audio), 2))
        assert interior[(-cut) % 2::2] == [ref[i] for i in centers]
        print("cut", cut, "global centers", centers, "local reset", list(range(cut, len(audio), 2)))
    for received, video in ((8, 2), (9, 2), (13, 2), (13, 3), (16, 4)):
        stable = received if received == len(audio) else received - 1
        print(received, video, "stable audio", stable, "pairs", min(stable//4, video))
