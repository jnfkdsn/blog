"""One outstanding word. A successful store response does not modify memory."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Pins:
    tx: int
    write: bool
    address: int
    data: int
    req: bool
    grant: bool
    reply: bool
    error: bool
    read: int


class Port:
    def __init__(self, waits, fail):
        if not waits or any(not (0 <= g <= 10000 and 0 <= r <= 10000) for g, r in waits):
            raise ValueError("expected a nonempty script of grant,reply delays in 0..10000")
        self.waits, self.fail = waits, fail
        self.payload = None
        self.tx = self.age = 0
        self.accepted = False

    def cycle(self, req, write, address, data, mem):
        # A separate monitor of the master's pins, independent of the core's sent bit.
        if req == self.accepted:
            raise AssertionError("duplicate request or request withdrawn before grant")
        if req:
            if self.payload is None:
                self.payload = write, address, data
            if self.payload != (write, address, data):
                raise AssertionError("payload changed before grant")
        write, address, data = self.payload
        g, r = self.waits[self.tx % len(self.waits)]
        grant, reply = self.age == g, self.age == g + r
        error = reply and self.fail == (self.tx, address)
        value = 0
        if reply and not error and not write:
            value = int.from_bytes(mem[address : address + 4], "little")
        pins = Pins(self.tx, write, address, data, req, grant, reply, error, value)
        if reply:
            self.tx += 1
            self.age = 0
            self.accepted = False
            self.payload = None
        else:
            self.age += 1
            self.accepted |= grant
        return pins
