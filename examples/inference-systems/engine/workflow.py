"""Tool waits at a quiescent model boundary. One in-memory coordinator per task.

Replies come from a trusted local simulator. An invocation key survives retries.
All model calls are synchronous. No persistence or external transactions here.
"""
from dataclasses import dataclass
from .pages import reuse


@dataclass(frozen=True)
class Call:
    task: str
    branch: str
    serial: int


@dataclass(frozen=True)
class Wait:
    owner: tuple
    prompt: tuple
    scope: str
    retained: bool


class Pauses:
    def __init__(self, task, pool):
        self.task, self.pool = task, pool
        self.waiting, self.receipts = {}, {}
        self.serial = 0

    def pause(self, owner, tokens, scope, retain=True):
        if self.pool.current(owner).length != len(tokens):
            raise ValueError("wait only after committing all stored input")
        if any(w.owner == owner for w in self.waiting.values()):
            raise ValueError("already waiting")
        self.serial += 1
        call = Call(self.task, owner[0], self.serial)
        self.waiting[call] = Wait(owner, tuple(tokens), scope, retain)
        if not retain:
            self.pool.drop(owner)
        return call

    def cancel(self, call):
        w = self.waiting.pop(call, None)
        if w is not None and w.retained:
            self.pool.drop(w.owner)
        return w is not None

    def receive(self, call, result):
        if call in self.receipts:
            if self.receipts[call] != result:
                raise ValueError("conflicting result")
            return "duplicate"
        if call not in self.waiting:
            return "stale"
        self.receipts[call] = result
        return "ready"

    def resume(self, call, *, authorized, scope, render):
        """A single-use handoff. Retry model work from the returned IDs, not the tool."""
        if call not in self.waiting or call not in self.receipts:
            raise ValueError("no active completed call")
        if not authorized:
            self.cancel(call)
            raise PermissionError("cannot use this result")
        wait = self.waiting[call]
        tokens = tuple(render(self.receipts[call]))
        _, _, n = reuse(wait.prompt, tokens, self.pool.width,
                        same_identity=wait.retained and scope==wait.scope)
        # Reattach only the validated complete pages and discard any remaining suffix.
        dest = (call.branch, "resumed", call.serial, self.task)
        if n:
            self.pool.fork(wait.owner, dest, n)
        else:
            self.pool.open(dest)
        self.cancel(call)
        return dest, n, tokens
