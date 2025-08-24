
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from .networks import QNetwork
from .replay_buffers import PERBuffer

class DQNAgent:
    def __init__(self, obs_shape, n_actions, arch="mlp", window=32,
                 dueling=False, noisy=False, double=True, per=True,
                 gamma=0.99, lr=1e-4, batch_size=64, buffer_size=100_000, device=None):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.double = double
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.arch = arch
        self.window = window
        self.noisy = noisy
        self.policy_net = QNetwork(obs_shape, n_actions, arch=arch, window=window, dueling=dueling, noisy=noisy).to(self.device)
        self.target_net = QNetwork(obs_shape, n_actions, arch=arch, window=window, dueling=dueling, noisy=noisy).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.per = per
        if per:
            self.memory = PERBuffer(buffer_size)
        else:
            self.memory = deque(maxlen=buffer_size)
        self.loss_fn = nn.SmoothL1Loss(reduction='none')  # Huber

    def select_action(self, state, epsilon=0.05):
        self.policy_net.eval()
        with torch.no_grad():
            q = self.policy_net(self._to_tensor(state))
            a = int(q.argmax(dim=1).item())
        self.policy_net.train()
        # NoisyNet handles exploration internally; otherwise epsilon-greedy
        if not self.noisy and np.random.rand() < epsilon:
            a = np.random.randint(self.n_actions)
        return a

    def _to_tensor(self, s):
        x = torch.tensor(s, dtype=torch.float32, device=self.device)
        if self.arch == "mlp":
            return x.unsqueeze(0)
        elif self.arch == "cnn1d":
            return x.unsqueeze(0)  # (C=5,L) -> add batch
        elif self.arch == "cnn2d":
            return x.unsqueeze(0)  # (1,5,W) -> add batch
        else:
            return x.unsqueeze(0)

    def push(self, s,a,r,ns,d):
        if self.per:
            self.memory.push(s,a,r,ns,d)
        else:
            self.memory.append((s,a,r,ns,d))

    def sample_batch(self):
        if self.per:
            batch = self.memory.sample(self.batch_size)
            s = torch.stack([self._to_tensor(x).squeeze(0) for x in batch["states"]])
            ns = torch.stack([self._to_tensor(x).squeeze(0) for x in batch["next_states"]])
            a = torch.tensor(batch["actions"], dtype=torch.int64, device=self.device).unsqueeze(1)
            r = torch.tensor(batch["rewards"], dtype=torch.float32, device=self.device).unsqueeze(1)
            d = torch.tensor(batch["dones"], dtype=torch.float32, device=self.device).unsqueeze(1)
            w = torch.tensor(batch["weights"], dtype=torch.float32, device=self.device).unsqueeze(1)
            return s, a, r, ns, d, w, batch["idxs"]
        else:
            import random
            batch = random.sample(self.memory, self.batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
            s = torch.stack([self._to_tensor(x).squeeze(0) for x in states])
            ns = torch.stack([self._to_tensor(x).squeeze(0) for x in next_states])
            a = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
            r = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
            d = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)
            w = torch.ones_like(r)
            return s, a, r, ns, d, w, None

    def train_step(self):
        if (self.per and self.memory.size < self.batch_size) or (not self.per and len(self.memory) < self.batch_size):
            return None
        s,a,r,ns,d,w,idxs = self.sample_batch()
        q = self.policy_net(s).gather(1, a)
        with torch.no_grad():
            if self.double:
                next_actions = self.policy_net(ns).argmax(dim=1, keepdim=True)
                next_q = self.target_net(ns).gather(1, next_actions)
            else:
                next_q = self.target_net(ns).max(dim=1, keepdim=True)[0]
            target = r + (1 - d) * self.gamma * next_q
        td_error = target - q
        loss = (self.loss_fn(q, target) * w).mean()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 5.0)
        self.optimizer.step()
        if self.per:
            self.memory.update_priorities(idxs, td_error.detach().cpu().numpy().flatten())
        return float(loss.item())

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
