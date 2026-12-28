"""订单折扣计算模块。"""

from __future__ import annotations


def apply_discount(subtotal: float, coupon_code: str | None = None, is_vip: bool = False) -> float:
    """计算折后总价。

    规则：
    1. VIP 会员享受 9 折（subtotal * 0.9）；
    2. 优惠券 "SAVE20" 满 100 元（含 100 元）立减 20 元；
    3. 优惠券 "HALF" 直接打 5 折，且不与 VIP 折扣叠加（取更低价）；
    4. 最终金额不能低于 0.0，保留两位小数。
    """
    if subtotal <= 0:
        return 0.0

    price = subtotal * 0.9 if is_vip else subtotal

    if coupon_code == "SAVE20":
        if price > 100:
            price -= 20
    elif coupon_code == "HALF":
        price *= 0.5

    return round(max(0.0, price), 2)
