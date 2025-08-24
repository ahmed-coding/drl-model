
import numpy as np
import pandas as pd

class TradingEnv:
    """
    Minimal trading env:
    - Single asset
    - Discrete actions: 0 hold, 1 buy 1 unit, 2 sell 1 unit
    - Reward: delta in total equity (mark-to-market)
    Observation:
    - Windowed OHLCV features (pct change) shaped for feature extractor choice.
    """
    def __init__(self, df: pd.DataFrame, window=32, normalize=True, fee=0.0, features="mlp"):
        self.df = df.copy()
        self.window = window
        self.normalize = normalize
        self.fee = fee
        self.features = features
        assert all(c in df.columns for c in ["Open","High","Low","Close","Volume"])
        self.prices = df["Close"].values.astype(np.float32)
        # feature tensor: pct-change of OHLCV
        feats = df[["Open","High","Low","Close","Volume"]].pct_change().replace([np.inf,-np.inf],0).fillna(0)
        self.features_array = feats.values.astype(np.float32)
        self.reset()

    def reset(self):
        self.step_idx = self.window
        self.cash = 10000.0
        self.pos = 0.0  # units
        self.equity = self.cash
        return self._obs()

    def _obs(self):
        sl = slice(self.step_idx - self.window, self.step_idx)
        x = self.features_array[sl]  # (window, 5)
        if self.features == "cnn2d":
            # (C=1, H=5, W=window)
            return np.expand_dims(x.T, (0,))
        elif self.features == "cnn1d":
            # (C=5, L=window)
            return x.T
        else:
            # mlp: flatten
            return x.flatten()

    def step(self, action:int):
        price = float(self.prices[self.step_idx])
        # execute
        if action == 1:  # buy 1
            if self.cash >= price:
                self.cash -= price * (1 + self.fee)
                self.pos += 1.0
        elif action == 2:  # sell 1
            if self.pos >= 1.0:
                self.pos -= 1.0
                self.cash += price * (1 - self.fee)
        # advance
        self.step_idx += 1
        done = self.step_idx >= len(self.prices)
        next_price = float(self.prices[min(self.step_idx, len(self.prices)-1)])
        new_equity = self.cash + self.pos * next_price
        reward = new_equity - self.equity
        self.equity = new_equity
        return self._obs(), float(reward), bool(done), {"equity": self.equity, "price": next_price}
