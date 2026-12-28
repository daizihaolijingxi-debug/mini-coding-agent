from pricing import apply_discount


def test_save20_boundary_exact_100() -> None:
    assert apply_discount(100.0, coupon_code="SAVE20", is_vip=False) == 80.0


def test_half_coupon_not_stacked_with_vip() -> None:
    assert apply_discount(100.0, coupon_code="HALF", is_vip=True) == 50.0


def test_vip_only() -> None:
    assert apply_discount(200.0, is_vip=True) == 180.0


def test_save20_below_threshold() -> None:
    assert apply_discount(99.0, coupon_code="SAVE20", is_vip=False) == 99.0
