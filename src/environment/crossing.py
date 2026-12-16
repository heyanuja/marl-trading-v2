"""A uniform crossing auction with a finite external liquidity provider."""

import numpy as np

from .trading_env import BPS, MarketBatch, _fraction_available


class CrossingMarket(MarketBatch):
    """Match opposing orders pro rata at mid, then send only net flow outside.

    Bids can spend cash plus a guaranteed minimum from simultaneous sales.
    This avoids circular funding dependencies between auctions in different
    assets. Further sale proceeds remain in cash after settlement.
    """

    @staticmethod
    def _match_side(requests, total, matched):
        share = np.divide(matched, total, out=np.zeros_like(total), where=total > 0)
        return requests * share

    def _clear(self, orders, offers, depth):
        if not self.config.shared:
            return super()._clear(orders, offers, depth)
        cfg = self.config
        cap = (cfg.fee_bps + cfg.half_spread_bps + cfg.impact_bps) / BPS

        # Crossing can only increase sale fills and decrease per-unit costs.
        sales = offers.sum(axis=1, keepdims=True)
        minimum = offers * _fraction_available(depth, sales) * (1 - cap)
        available = self.cash + minimum.sum(axis=-1)
        bids = np.maximum(orders, 0)
        bids *= _fraction_available(available, bids.sum(axis=-1) * (1 + cap))[..., None]

        buys = bids.sum(axis=1, keepdims=True)
        matched = np.minimum(buys, sales)
        cross_buy = self._match_side(bids, buys, matched)
        cross_sell = self._match_side(offers, sales, matched)
        outside_buy, self.buy_usage, buy_cost = self._fill_side(bids - cross_buy, depth)
        outside_sell, self.sell_usage, sell_cost = self._fill_side(offers - cross_sell, depth)
        bought = outside_buy + cross_buy
        sold = outside_sell + cross_sell
        costs = buy_cost + sell_cost + (cross_buy + cross_sell) * (cfg.fee_bps / BPS)
        settled = self.cash + (sold - bought - costs).sum(axis=-1)
        if (settled < -1e-8).any():
            raise ArithmeticError("Auction exceeded the guaranteed cash budget")
        self.cash = np.maximum(settled, 0)
        return bids, bought, sold, costs, cross_buy - cross_sell
