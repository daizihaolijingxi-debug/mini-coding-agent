from stats import summarize_error_rate


def test_case_insensitive_error_level() -> None:
    logs = [
        "[INFO] api: request ok",
        "[error] auth: invalid signature",
        "[ERROR] db: timeout",
        "malformed line ignored",
        "[warn] cache: miss",
    ]
    res = summarize_error_rate(logs)
    assert res == {"total": 4, "errors": 2, "error_rate": 0.5}


def test_empty_logs_safe() -> None:
    assert summarize_error_rate([]) == {"total": 0, "errors": 0, "error_rate": 0.0}
