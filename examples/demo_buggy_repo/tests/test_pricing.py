"""演示仓库单元测试（初始状态有 2 个失败用例，供 Agent 跑 pytest 定位并修复）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pricing import OrderItem, apply_discount, calculate_subtotal


def test_subtotal_basic() -> None:
    items = [OrderItem("键盘", 199.5, 1), OrderItem("鼠标", 50.0, 2)]
    assert calculate_subtotal(items) == 299.5


def test_save20_boundary_exact_100() -> None:
    """满 100（含 100）应立减 20，预期 80.0。"""
    assert apply_discount(100.0, coupon_code="SAVE20", is_vip=False) == 80.0


def test_half_coupon_not_stacked_with_vip() -> None:
    """HALF 优惠券不与 VIP 叠加，应取更低价（100 * 0.5 = 50.0），而非 100 * 0.9 * 0.5 = 45.0。"""
    assert apply_discount(100.0, coupon_code="HALF", is_vip=True) == 50.0


def test_vip_only() -> None:
    assert apply_discount(200.0, is_vip=True) == 180.0
