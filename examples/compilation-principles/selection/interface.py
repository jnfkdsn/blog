"""Caller-visible types. A handle is opaque to the caller."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Ticket:
    length: int
    handle: object


@dataclass(frozen=True)
class Short:
    required: int
