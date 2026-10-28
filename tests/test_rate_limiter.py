from src.services.arxiv.rate_limiter import RateLimiter


class FakeTime:
    """A clock that only moves when something sleeps (or the test advances it)."""

    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_first_call_does_not_wait():
    t = FakeTime()
    RateLimiter(3.0, clock=t.clock, sleep=t.sleep).wait()

    assert t.sleeps == []


def test_waits_only_for_the_rest_of_the_interval():
    t = FakeTime()
    limiter = RateLimiter(3.0, clock=t.clock, sleep=t.sleep)

    limiter.wait()
    t.now += 1.0  # e.g. parsing took 1 second
    limiter.wait()

    assert t.sleeps == [2.0]


def test_no_wait_when_interval_already_passed():
    t = FakeTime()
    limiter = RateLimiter(3.0, clock=t.clock, sleep=t.sleep)

    limiter.wait()
    t.now += 5.0
    limiter.wait()

    assert t.sleeps == []
