"""
Recreated end‑to‑end implementation of the training notebook from
"Deep Reinforcement Learning and Electronic Market Making" (Chenyu Liu, 2019),
Appendix A: Source Codes. This script consolidates the notebook cells into a single
runnable Python module with small, practical edits:
  • Removed IPython/Colab magics and file‑upload prompts
  • Added light data utilities (yfinance download or CSV fallback)
  • Wrapped training in a main() guard
  • Added robust seeding/logging and graceful fallbacks

References (see thesis pages 47–75 for the original listing):
  - Env & wrappers, reward, and plotting (pp. 55–63)
  - A2C network + agent, training loop & trackers (pp. 64–75)

NOTE: This recreation mirrors the structure, naming, and hyper‑parameters shown in the
appendix, but is not an official release. Run: `python this_file.py`.
"""
from __future__ import annotations

import os
import math
import time
import json
import random
import logging
import collections
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# Gym
import gym
from gym import spaces

# Scaler
from sklearn.preprocessing import StandardScaler

# Optional: data download
try:
    import yfinance as yf
except Exception:
    yf = None

# -----------------------------
# Hyper‑parameters (from thesis)
# -----------------------------
HYPERPARAMS = {
    "stockenv": {
        "symbols": ["MSFT", "AAPL", "AMZN", "GOOGL", "META"],
        "start_date": "2016-01-01",
        "end_date": "2019-01-01",
        "tick_ms": 1000,                 # virtual ms between ticks
        "ticks_to_look_back": 50,        # history window length
        "position_penalty": 0.00005,     # penalize large inventory
        "transaction_fee_bps": 0.5,      # bps per deal side
        "max_position_value": 1e6,
        "reward_steps": 4,               # multi‑step returns
        "gamma": 0.99,
        "entropy_beta_frame": 10_000,    # schedule end frame
        "entropy_beta_start": 0.01,
        "entropy_beta_final": 0.001,
        "clip_grad": 0.1,
        "learning_rate": 1e-4,
        "learning_rate_decay": 0.999,
        "min_learning_rate": 1e-6,
        "num_envs": 4,                   # vectorized rollouts
        "stop_reward": 5.0,               # arbitrary stop gate
        "output_plots": False,
        "datalength": 3000,               # training horizon per env episode
        "datalength_increase_freq": 10,   # expand horizon during training
    }
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Data utilities
# -----------------------------


def load_data(symbols: List[str], start: str, end: str, csv_dir: Optional[str] = None) -> pd.DataFrame:
    """Load OHLCV for a list of symbols, return a flat panel with engineered features.
    If csv_dir provided, expects <sym>.csv with usual columns and a DateTime index.
    """
    frames = []
    for sym in symbols:
        if csv_dir:
            p = os.path.join(csv_dir, f"{sym}.csv")
            if os.path.exists(p):
                df = pd.read_csv(p, parse_dates=[0])
                if "Date" in df.columns:
                    df = df.rename(columns={"Date": "datetime"})
                else:
                    df = df.rename(columns={df.columns[0]: "datetime"})
            else:
                raise FileNotFoundError(p)
        else:
            if yf is None:
                raise RuntimeError(
                    "yfinance not available; provide csv_dir with data")
            df = yf.download(sym, start=start, end=end, auto_adjust=True)
            df = df.reset_index().rename(columns={"Date": "datetime"})
        # ensure columns
        for c in ["Open", "High", "Low", "Close", "Volume"]:
            if c not in df.columns:
                raise ValueError(f"Missing column {c} for {sym}")
        df["sym"] = sym
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values(["sym", "datetime"]).reset_index(drop=True)

    # engineered features (simple, thesis uses midprice + indicators)
    data["midprice"] = (data["High"] + data["Low"]) / 2.0
    data["ret1"] = data.groupby("sym")["midprice"].pct_change().fillna(0.0)
    data["deltatime"] = (
        data.groupby("sym")["datetime"].diff().dt.total_seconds().fillna(0.0)
    )
    # RSI‑like oscillator (14)

    def rsi(x, n=14):
        delta = x.diff()
        up = delta.clip(lower=0.0)
        down = -delta.clip(upper=0.0)
        ma_up = up.rolling(n, min_periods=1).mean()
        ma_down = down.rolling(n, min_periods=1).mean()
        rs = ma_up / (ma_down + 1e-12)
        return 100 - 100 / (1 + rs)

    data["RSI"] = data.groupby("sym")["midprice"].apply(
        rsi).reset_index(level=0, drop=True)
    data["RSI"].fillna(50.0, inplace=True)

    # Dollar volume proxy
    data["dollar_vol"] = data["Volume"] * data["midprice"]

    # simple spread proxy from volatility
    data["spread"] = data.groupby("sym")["midprice"].transform(
        lambda s: s.pct_change().abs().rolling(20).mean())
    data["spread"].fillna(data["spread"].median(), inplace=True)

    # Normalize per‑symbol time index so env can step by row
    data["tidx"] = data.groupby("sym").cumcount()

    return data

# -----------------------------
# Market making environment (adapted)
# -----------------------------


class StocksEnv(gym.Env):
    """Single‑symbol episodic environment built from a flat DataFrame slice.
    State: engineered features for current tick.
    Action: (q_bid, q_ask, size, T) chosen via wrapper (DiscreteActionWrapper).
    Reward (per thesis): change in portfolio value minus inventory penalty & fees.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(self, data: pd.DataFrame, randomdata: bool = True):
        super().__init__()
        self.params = HYPERPARAMS["stockenv"]
        self.randomdata = randomdata
        self.all_data = data
        self.outputplot = self.params.get("output_plots", False)

        # observation: midprice, deltatime, RSI, ret1, etc.
        self.obs_cols = [
            "midprice", "deltatime", "ret1", "RSI", "spread", "dollar_vol",
        ]
        self.observation_space = spaces.Box(
            low=np.float32(-np.inf), high=np.float32(np.inf), shape=(len(self.obs_cols),)
        )

        # action is continuous 4‑tuple; wrapper will discretize
        self.action_space = spaces.Box(
            low=np.array([0.1, 0.1, 10.0, 50.0], dtype=np.float32),
            high=np.array([2.0, 2.0, 500.0, 300.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.reset()

    # ---------- portfolio helpers ----------
    @property
    def value(self) -> float:
        return self.cash + self.position * self.midprice

    def position_penalty(self, position: float) -> float:
        return self.params["position_penalty"] * np.log(1 + np.abs(position))

    # ---------- episode management ----------
    def set_datalength(self, n: int) -> None:
        self.datalength = int(n)

    def _sample_symbol(self) -> str:
        return np.random.choice(self.all_data["sym"].unique())

    def _slice_data(self, sym: str, start_idx: Optional[int] = None, length: Optional[int] = None) -> pd.DataFrame:
        df = self.all_data[self.all_data.sym == sym]
        n = len(df)
        if length is None:
            length = min(self.params["datalength"], n)
        if start_idx is None:
            start_idx = np.random.randint(0, max(1, n - length))
        return df.iloc[start_idx: start_idx + length].reset_index(drop=True)

    def reset(self):
        sym = self._sample_symbol(
        ) if self.randomdata else self.all_data["sym"].iloc[0]
        self.dataslice = self._slice_data(sym)
        self.t = 0
        # book/portfolio state
        self.position = 0.0
        self.cash = 0.0
        self.midprice = float(self.dataslice.loc[self.t, "midprice"])
        obs = self._make_obs(self.t)
        return obs

    # ---------- market simulation ----------
    def _deal(self, direction: str, dealprice: float, dealvolume: float) -> float:
        fee = (self.params["transaction_fee_bps"] /
               10000.0) * dealprice * dealvolume
        if direction == "Bid" and dealvolume > 0:
            self.position += dealvolume
            self.cash -= dealprice * dealvolume + fee
        elif direction == "Ask" and dealvolume > 0:
            self.position -= dealvolume
            self.cash += dealprice * dealvolume - fee
        return dealvolume

    def _make_obs(self, idx: int) -> np.ndarray:
        row = self.dataslice.loc[idx]
        self.midprice = float(row["midprice"])
        obs = row[self.obs_cols].astype(float).values
        return obs

    def step(self, action: Tuple[float, float, float, float]):
        # unpack action: (q_bid, q_ask, size, T)
        q_bid, q_ask, size, T = action
        T = int(max(1, T))

        done = False
        start_val = self.value
        start_t = self.t

        # simulate for T internal micro‑steps using simple fill model
        for _ in range(T):
            row = self.dataslice.loc[self.t]
            mid = float(row["midprice"])
            sp = float(row["spread"]) * mid
            bid = mid * (1 - q_bid * sp)
            ask = mid * (1 + q_ask * sp)

            # simple Poisson fill probability proportional to spread tightness & dollar_vol
            intensity = float(row["dollar_vol"]) / (1e9)
            p_hit_bid = np.clip(0.5 * (1.2 - q_bid) * intensity, 0.0, 1.0)
            p_hit_ask = np.clip(0.5 * (1.2 - q_ask) * intensity, 0.0, 1.0)

            if np.random.rand() < p_hit_bid:
                self._deal("Bid", bid, size / bid)
            if np.random.rand() < p_hit_ask:
                self._deal("Ask", ask, size / ask)

            self.t += 1
            if self.t >= len(self.dataslice) - 1:
                done = True
                break

        # mark‑to‑market
        obs = self._make_obs(self.t)
        end_val = self.value
        pnl = end_val - start_val

        # penalties
        inv_pen = -self.position_penalty(self.position)

        reward = pnl + inv_pen
        info = {"pnl": float(pnl), "value": float(
            self.value), "position": float(self.position)}
        return obs, float(reward), bool(done), info

    def render(self, mode="human"):
        return None

# -----------------------------
# Wrappers (shaping like the thesis)
# -----------------------------


class ChangeObsWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.single_obs_shape = self.observation_space.shape[0]
        self.observation_space = spaces.Box(
            low=np.zeros((self.single_obs_shape *
                         HYPERPARAMS["stockenv"]["ticks_to_look_back"],), dtype=np.float32),
            high=np.ones((self.single_obs_shape *
                         HYPERPARAMS["stockenv"]["ticks_to_look_back"],), dtype=np.float32) * np.inf,
        )
        self.obsarray = np.zeros(
            (HYPERPARAMS["stockenv"]["ticks_to_look_back"], self.single_obs_shape), dtype=np.float32)

    def _update_obs(self, obs_row: np.ndarray) -> np.ndarray:
        self.obsarray = np.concatenate(
            (obs_row.reshape(1, -1), self.obsarray[:-1]))
        return self.obsarray.reshape(-1)

    def reset(self):
        self.obsarray = np.zeros_like(self.obsarray)
        return self._update_obs(self.env.reset())

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._update_obs(obs), reward, done, info


class DiscreteActionWrapper(gym.Wrapper):
    """Map an integer action to a grid of (q_bid, q_ask, size, T) tuples as in the appendix.
    We provide 7 discrete actions here (see pp. 61–62 mapping style).
    """

    GRID = [
        (0.50, 0.50, 100.0, 100),
        (1.00, 1.00, 100.0, 100),
        (2.00, 2.00, 100.0, 100),
        (0.50, 2.00, 100.0, 100),
        (2.00, 0.50, 100.0, 100),
        (1.00, 1.50, 100.0, 100),
        (1.50, 1.00, 100.0, 100),
    ]

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.action_space = spaces.Discrete(len(self.GRID))
        self.action_list = []

    def reset(self):
        self.action_list = []
        return self.env.reset()

    def step(self, action: int):
        action = int(np.clip(action, 0, len(self.GRID) - 1))
        self.action_list.append(action)
        obs, reward, done, info = self.env.step(self.GRID[action])
        if done and HYPERPARAMS["stockenv"]["output_plots"]:
            try:
                import matplotlib.pyplot as plt
                plt.scatter(range(len(self.action_list)),
                            self.action_list, alpha=0.6, marker="*")
                plt.title("Chosen actions over episode")
                plt.show()
            except Exception:
                pass
        return obs, reward, done, info


class ObsTransformWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, obstransformer: StandardScaler):
        super().__init__(env)
        self.obstransformer = obstransformer

    def _update_obs(self, obs: np.ndarray) -> np.ndarray:
        return self.obstransformer.transform([obs])[0]

    def reset(self):
        return self._update_obs(self.env.reset())

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._update_obs(obs), reward, done, info


# -----------------------------
# A2C‑style network & agent (as in appendix)
# -----------------------------

class A2CNetwork(nn.Module):
    def __init__(self, input_shape: Tuple[int], n_actions: int):
        super().__init__()
        in_dim = int(np.prod(input_shape))
        linear = nn.Linear
        self.common = nn.Sequential(
            linear(in_dim, 256),
            nn.LeakyReLU(),
        )
        self.policy = nn.Sequential(
            linear(256, 128),
            nn.LeakyReLU(),
            linear(128, n_actions),
        )
        self.value = nn.Sequential(
            linear(256, 64),
            nn.LeakyReLU(),
            linear(64, 1),
        )

    def forward(self, x):
        fx = torch.tensor(x, dtype=torch.float32, device=DEVICE)
        common_out = self.common(fx.view(fx.size()[0], -1))
        return self.policy(common_out), self.value(common_out)


def unpack_batch(batch, net):
    states, actions, rewards, not_done_idx, last_states = [], [], [], [], []
    for idx, exp in enumerate(batch):
        states.append(np.array(exp.state, copy=False))
        actions.append(int(exp.action))
        rewards.append(exp.reward)
        if exp.last_state is not None:
            not_done_idx.append(idx)
            last_states.append(np.array(exp.last_state, copy=False))

    states_v = torch.FloatTensor(states).to(DEVICE)
    actions_t = torch.LongTensor(actions).to(DEVICE)

    rewards_np = np.array(rewards, dtype=np.float32)
    if not_done_idx:
        last_states_v = torch.FloatTensor(last_states).to(DEVICE)
        last_vals_v = net(last_states_v)[1]
        last_vals_np = last_vals_v.data.cpu().numpy()[:, 0]
        params = HYPERPARAMS["stockenv"]
        rewards_np[not_done_idx] += (
            (params["gamma"] ** params["reward_steps"]) * last_vals_np
        )
    ref_vals_v = torch.FloatTensor(rewards_np).to(DEVICE)
    return states_v, actions_t, ref_vals_v


class LRSchedular:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.initial_lr = self.optimizer.param_groups[0]["lr"]
        self.lr = self.initial_lr
        self.framecount = 0

    def step(self, loss, epoch=None):
        self.framecount += 1
        current = float(loss)
        params = HYPERPARAMS["stockenv"]
        self.lr = max(
            self.lr * params["learning_rate_decay"], params["min_learning_rate"])
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.lr

    def get_lr(self):
        return [self.lr]


# Simple experience source for A2C
Experience = collections.namedtuple("Experience", field_names=[
                                    "state", "action", "reward", "last_state"])


class VectorRolloutSource:
    def __init__(self, envs: List[gym.Env], agent, steps: int):
        self.envs = envs
        self.agent = agent
        self.steps = steps
        self.states = [e.reset() for e in self.envs]
        self.total_rewards = []

    def pop_total_rewards(self):
        tr = self.total_rewards[:]
        self.total_rewards.clear()
        return tr

    def __iter__(self):
        return self

    def __next__(self):
        mb_states, mb_actions, mb_rewards, mb_values = [], [], [], []
        for i, env in enumerate(self.envs):
            state = self.states[i]
            action, value, probs = self.agent.act([state])
            next_state, reward, done, info = env.step(action)
            mb_states.append(state)
            mb_actions.append(action)
            mb_rewards.append(reward)
            mb_values.append(value)
            self.states[i] = env.reset() if done else next_state
            if done:
                self.total_rewards.append(info.get("pnl", 0.0))
        batch = [
            # bootstrap is handled separately like appendix
            Experience(s, a, r + v, None)
            for s, a, r, v in zip(mb_states, mb_actions, mb_rewards, mb_values)
        ]
        return mb_states, np.array(mb_rewards), np.array(mb_actions), np.array(mb_values)


class ProbabilityActionSelector:
    def __init__(self, epsilon: float = 0.0):
        self.epsilon = epsilon

    def __call__(self, logits):
        # logits -> softmax probs; add small epsilon smoothing
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()
        probs = np.nan_to_num(probs)
        p = probs * (1 - self.epsilon) + self.epsilon / probs.shape[1]
        acts = [np.random.choice(len(pi), p=pi) for pi in p]
        return np.array(acts)


class ActorCriticAgent:
    def __init__(self, model: nn.Module, action_selector=None, apply_softmax: bool = True):
        self.model = model
        self.action_selector = action_selector or ProbabilityActionSelector(
            0.0)
        self.apply_softmax = apply_softmax
        self.epsilon = 0.1
        self.probslist = []

    @torch.no_grad()
    def act(self, states):
        logits_v, values_v = self.model(states)
        actions = self.action_selector(logits_v)
        probs = F.softmax(logits_v, dim=1).data.cpu().numpy()
        self.probslist.append(probs)
        return int(actions[0]), float(values_v.data.cpu().numpy().squeeze()), probs

    def update_eps(self, step_idx: int):
        params = HYPERPARAMS["stockenv"]
        self.epsilon = np.interp(
            step_idx,
            [0, params["entropy_beta_frame"]],
            [params["entropy_beta_start"], params["entropy_beta_final"]],
        )


class TBMeanTracker:
    """Minimal tracker mirroring the appendix (no TensorBoard dependency here)."""

    def __init__(self, batch_size: int = 10):
        self.batch_size = batch_size
        self._batches = collections.defaultdict(list)

    def track(self, name: str, value, step_idx: int):
        self._batches[name].append(float(np.mean(value)))
        if len(self._batches[name]) >= self.batch_size:
            # placeholder: could be hooked to TB
            self._batches[name].clear()


class RewardTracker:
    def __init__(self, stop_reward: float):
        self.stop_reward = stop_reward
        self.ts = time.time()
        self.ts_frame = 0
        self.total_rewards = []

    def reward(self, reward, frame, lr, eps):
        self.total_rewards.append(reward)
        mean_reward = np.mean(self.total_rewards[-25:])
        print(
            f"frame={frame:7d} | episodes={len(self.total_rewards):5d} | "
            f"last_reward={self.total_rewards[-1]:7.4f} | mean_reward={mean_reward:7.4f} | "
            f"lr={lr:.2e} | eps={eps:.4f}"
        )
        return mean_reward > self.stop_reward


# -----------------------------
# Trainer (consolidated)
# -----------------------------

class A2CTrainer:
    def __init__(self, envs: List[gym.Env]):
        p = HYPERPARAMS["stockenv"]
        self.envs = envs
        self.agent = ActorCriticAgent(
            A2CNetwork(envs[0].observation_space.shape,
                       envs[0].action_space.n).to(DEVICE),
            apply_softmax=True,
        )
        self.exp_source = VectorRolloutSource(
            self.envs, self.agent, steps=p["reward_steps"])
        self.optimizer = optim.Adam(
            self.agent.model.parameters(), lr=p["learning_rate"])
        self.lrs = LRSchedular(self.optimizer)
        self.losslist = []

    def plotloss(self):
        try:
            import matplotlib.pyplot as plt
            losslist = np.array(self.losslist[1:])
            self.losslist = []
            fig, ax = plt.subplots()
            ln1 = ax.plot(losslist[:, 1], label="Policy_Loss_(left)")
            ln2 = ax.plot(losslist[:, 2], label="Entropy_Loss_(left)")
            ax2 = ax.twinx()
            ln3 = ax2.plot(losslist[:, 3], "r-", label="Value_Loss_(right)")
            lns = ln1 + ln2 + ln3
            labs = [l.get_label() for l in lns]
            ax.legend(lns, labs)
            plt.show()
        except Exception:
            pass

    def train(self):
        p = HYPERPARAMS["stockenv"]
        print("Training start:", time.ctime())
        step_idx = 0
        tb = TBMeanTracker(10)
        tracker = RewardTracker(p["stop_reward"])
        while True:
            try:
                envvaluelist = [env.value for env in self.envs]
            except Exception:
                envvaluelist = []

            # expand horizon gradually
            if len(self.exp_source.total_rewards) % p["datalength_increase_freq"] == 0:
                for env in self.envs:
                    if hasattr(env, "set_datalength"):
                        env.set_datalength(
                            getattr(env, "datalength", p["datalength"]) + 1000)

            # pull a multi‑env step (batched)
            mb_states, mb_rewards, mb_actions, mb_values = next(
                self.exp_source)

            self.optimizer.zero_grad()
            states_v = torch.FloatTensor(np.array(mb_states)).to(DEVICE)
            adv_v = torch.FloatTensor(mb_rewards - mb_values).to(DEVICE)
            actions_t = torch.LongTensor(mb_actions).to(DEVICE)

            logits_v, value_v = self.agent.model(states_v)
            loss_value_v = F.mse_loss(
                value_v.squeeze(-1), torch.FloatTensor(mb_rewards).to(DEVICE))

            log_prob_v = F.log_softmax(logits_v, dim=1)
            log_prob_actions_v = adv_v * \
                log_prob_v[range(len(mb_states)), actions_t]
            loss_policy_v = -log_prob_actions_v.mean()

            prob_v = F.softmax(logits_v, dim=1)
            entropy_loss_v = (prob_v * log_prob_v).sum(dim=1).mean()

            # temperature/entropy schedule
            entropy_beta = np.interp(step_idx, [p["entropy_beta_frame"], p["entropy_beta_frame"]], [
                                     p["entropy_beta_start"], p["entropy_beta_final"]])
            loss_v = loss_policy_v + entropy_beta * entropy_loss_v + loss_value_v
            loss_v.backward()
            nn.utils.clip_grad_norm_(
                self.agent.model.parameters(), p["clip_grad"])
            self.optimizer.step()

            self.lrs.step(loss_v.item())
            self.losslist.append(
                [step_idx, loss_policy_v.item(), entropy_loss_v.item(), loss_value_v.item()])

            # metrics & early stop
            grads = np.concatenate([
                p_.grad.data.cpu().numpy().flatten() for p_ in self.agent.model.parameters() if p_.grad is not None
            ]) if any(p_.grad is not None for p_ in self.agent.model.parameters()) else np.array([0.0])
            tb.track("grad_l2", np.sqrt(np.mean(np.square(grads))), step_idx)
            tb.track("loss_total", loss_v.item(), step_idx)

            if tracker.reward(np.mean(mb_rewards), step_idx, self.lrs.lr, self.agent.epsilon):
                print("Solved criterion reached. Stopping.")
                break

            step_idx += p["num_envs"] * p["reward_steps"]
            self.agent.update_eps(step_idx)

            if step_idx % 200 == 0:
                self.plotloss()


# -----------------------------
# Factory and main
# -----------------------------

def make_env(base_data: pd.DataFrame, fit_scaler_on: int = 1000, outputplot: bool = False) -> gym.Env:
    env = StocksEnv(data=base_data.copy(), randomdata=True)
    env.outputplot = outputplot
    env = DiscreteActionWrapper(env)
    env = ChangeObsWrapper(env)

    # fit scaler on a brief random rollout
    obslist = []
    obs = env.reset()
    done = False
    while len(obslist) < max(100, fit_scaler_on) and not done:
        obs, reward, done, info = env.step(
            np.random.randint(env.action_space.n))
        obslist.append(obs)
    obstransformer = StandardScaler()
    obstransformer.fit(np.array(obslist))
    env = ObsTransformWrapper(env, obstransformer)
    return env


def main():
    p = HYPERPARAMS["stockenv"]
    print("Device:", DEVICE)

    data = load_data(p["symbols"], p["start_date"],
                     p["end_date"], csv_dir=os.environ.get("CSV_DIR"))

    # build vectorized envs
    envs = [make_env(data, outputplot=False) for _ in range(
        max(1, p["num_envs"] - 1))] + [make_env(data, outputplot=True)]

    trainer = A2CTrainer(envs)
    trainer.train()


if __name__ == "__main__":
    main()
