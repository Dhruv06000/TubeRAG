import threading
from datetime import date


class DailyCap:
    """Global question counter shared by all visitors. Resets each day."""

    def __init__(self, limit: int):
        self.limit = limit
        self._day = date.today()
        self._count = 0
        self._lock = threading.Lock()

    def try_use(self) -> bool:
        with self._lock:
            today = date.today()
            if today != self._day:
                self._day, self._count = today, 0
            if self._count >= self.limit:
                return False
            self._count += 1
            return True