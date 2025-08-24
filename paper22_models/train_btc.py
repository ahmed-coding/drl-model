
import argparse
import os
import math
import numpy as np
import pandas as pd
import yfinance as yf
import torch
from tqdm import trange
from src.env.trading_env import TradingEnv
from agents.dqn_agent import DQNAgent


def load_data(csv_path=None, download_yfinance=False, symbol="BTC-USD", start="2021-01-01", end="2023-01-01", interval="1d"):
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    elif download_yfinance:
        df = yf.download(symbol, start=start, end=end,
                         interval=interval).reset_index()
    else:
        raise ValueError("Provide --data_csv or use --download_yfinance")
    df = df[["Open", "High", "Low", "Close", "Volume"]
            ].dropna().reset_index(drop=True)
    return df


def make_obs_shape(features, window):
    if features == "cnn2d":
        return (1, 5, window)
    elif features == "cnn1d":
        return (5, window)
    else:
        return (5*window,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_csv", type=str, default=None)
    ap.add_argument("--download_yfinance", action="store_true")
    ap.add_argument("--symbol", type=str, default="BTC-USD")
    ap.add_argument("--start", type=str, default="2021-01-01")
    ap.add_argument("--end", type=str, default="2023-01-01")
    ap.add_argument("--interval", type=str, default="1d")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--steps_per_target", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--buffer", type=int, default=100_000)
    ap.add_argument("--features", type=str, default="cnn2d",
                    choices=["mlp", "cnn1d", "cnn2d"])
    ap.add_argument("--model", type=str, default="noisy_dueling_double", choices=[
        "dqn", "double", "dueling", "noisy", "noisy_dueling_double"
    ])
    ap.add_argument("--per", action="store_true")
    ap.add_argument("--fee", type=float, default=0.0)
    args = ap.parse_args()

    df = load_data(args.data_csv, args.download_yfinance,
                   args.symbol, args.start, args.end, args.interval)
    env = TradingEnv(df, window=args.window,
                     fee=args.fee, features=args.features)
    obs_shape = make_obs_shape(args.features, args.window)
    n_actions = 3

    # decode model flags
    dueling = args.model in ["dueling", "noisy_dueling_double"]
    noisy = args.model in ["noisy", "noisy_dueling_double"]
    double = args.model in ["double", "noisy_dueling_double"]
    per = args.per or args.model in ["noisy_dueling_double"]

    agent = DQNAgent(
        obs_shape=obs_shape, n_actions=n_actions, arch=args.features if args.features != "mlp" else "mlp",
        window=args.window, dueling=dueling, noisy=noisy, double=double, per=per,
        gamma=args.gamma, lr=args.lr, batch_size=args.batch, buffer_size=args.buffer
    )

    total_steps = 0
    for ep in range(args.episodes):
        s = env.reset()
        done = False
        ep_reward = 0.0
        losses = []
        tbar = trange(len(df)-args.window,
                      desc=f"Episode {ep+1}/{args.episodes}")
        epsilon = max(0.01, 0.1 * (0.99 ** ep)) if not noisy else 0.01
        while not done:
            a = agent.select_action(s, epsilon=epsilon)
            ns, r, done, info = env.step(a)
            agent.push(s, a, r, ns, done)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
            s = ns
            total_steps += 1
            if total_steps % args.steps_per_target == 0:
                agent.update_target()
            tbar.update(1)
            ep_reward += r
            if done:
                tbar.close()
                print(
                    f"Episode {ep+1}: equity={info['equity']:.2f}, reward={ep_reward:.2f}, avg_loss={np.mean(losses) if losses else 0:.6f}")
                break


if __name__ == "__main__":
    main()
