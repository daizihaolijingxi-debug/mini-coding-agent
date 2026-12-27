"""演示用订单折扣计算模块（故意埋入 2 个典型业务逻辑 Bug，供 Agent 自动修复）。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class OrderItem:
    name: str
    unit_price: float
    quantity: int


def calculate_subtotal(items: list[OrderItem]) -> float:
    """计算商品小计。"""
    if not items:
        return 0.0
    total = 0.0
    for item in items:
        if item.unit_price < 0 or item.quantity < 0:
            raise ValueError("单价和数量不能为负数")
        total += item.unit_price * item.quantity
    return round(total, 2)


def apply_discount(subtotal: float, coupon_code: str | None = None, is_vip: bool = False) -> float:
    """计算折后总价。

    业务规则：
    1. VIP 会员享受 9 折（subtotal * 0.9）；
    2. 优惠券 "SAVE20" 满 100 元（含 100 元）立减 20 元；
    3. 优惠券 "HALF" 直接打 5 折，且不与 VIP 折扣叠加（取更低价）；
    4. 最终金额不能低于 0.0，保留两位小数。
    """
    if subtotal <= 0:
        return 0.0

    # Bug 1: VIP 折扣应先于满减或按规则单独计算，且 "HALF" 不应与 VIP 叠加
    price = subtotal * 0.9 if is_vip else subtotal

    if coupon_code == "SAVE20":
        # Bug 2: 边界条件写错，规则是满 100（含 100），这里写成了 > 100
        if price > 100:
            price -= 20
    elif coupon_code == "HALF":
        # Bug 1 延续：这里直接对已经打了 VIP 9 折的 price 再打 5 折，导致叠加折扣
        price *= 0.5

    return round(max(0.0, price), 2)
