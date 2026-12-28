from rate_limiter import SlidingWindowRateLimiter


def test_respects_max_requests_limit() -> None:
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0)
    assert limiter.allow("u1", 1.0) is True
    assert limiter.allow("u1", 2.0) is True
    assert limiter.allow("u1", 3.0) is False  # 第 3 次请求应被限流


def test_exact_window_boundary_expires() -> None:
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0)
    assert limiter.allow("u1", 0.0) is True
    assert limiter.allow("u1", 5.0) is True
    # 时刻 10.0 时，0.0 的记录恰好超过 10s 窗口应被清理，允许新请求通过
    assert limiter.allow("u1", 10.0) is True
    assert limiter.allow("u1", 10.5) is False
