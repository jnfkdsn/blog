"""Independent project. Edit this file or use --module to load a separate one."""
from interface import Short, Ticket


class Session:
    def __init__(self, slots):
        """Use the supplied list as the only persistent storage for records."""
        raise NotImplementedError("implement Session in your own copy")

    def select(self, batch, x, mask):
        """Return Ticket(length, handle) or Short(required)."""
        raise NotImplementedError

    def locate(self, handle, index):
        """Read only. Return the current physical slot for a live logical position."""
        raise NotImplementedError

    def release(self, handle):
        """Release a live result, including one with length zero."""
        raise NotImplementedError

    def free(self):
        """Read only. Return the number of free slots."""
        raise NotImplementedError
