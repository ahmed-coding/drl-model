
# Paper22 Models (DQN Variants for Crypto Trading)

This project implements the models described around *"Advancing Algorithmic Trading: A Multi‑Technique Enhancement of Deep Q‑Network Models"*:
- Vanilla **DQN**
- **Double DQN**
- **Dueling DQN**
- **Noisy DQN** (NoisyLinear exploration)
- **Prioritized Experience Replay (PER)**
- Feature extractors: **CNN1D** and **CNN2D**

## Structure
```
paper22_models/
  envs/trading_env.py
  models/replay_buffers.py
  models/noisy.py
  models/networks.py
  agents/dqn_agent.py
  train_btc.py
  requirements.txt
```
## Quick start (Colab or local)
```bash
pip install -r requirements.txt
python train_btc.py --data_csv BTC_USD_1d.csv --model noisy_dueling_double --features cnn2d --episodes 10
```
- Prepare a CSV with columns: `Open,High,Low,Close,Volume` (and optional `Date`).
- You can also use `--download_yfinance` to auto‑download BTC‑USD daily data.

## Examples
- Plain DQN (MLP on OHLCV changes):
```bash
python train_btc.py --model dqn --features mlp
```

- Double + Dueling + Noisy + PER with CNN2D windows:
```bash
python train_btc.py --model noisy_dueling_double --features cnn2d --window 64 --per --episodes 20
```

## Notes
- This is a concise research implementation for education/testing.
- For production, add: transaction costs, slippage, risk metrics, checkpointing.
