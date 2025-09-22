
import numpy as np
import random

class PERBuffer:
    """
    Proportional Prioritized Experience Replay (Schaul et al.)
    """
    def __init__(self, capacity:int, alpha:float=0.6, beta:float=0.4, beta_increment:float=1e-4, eps:float=1e-6):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.eps = eps
        self.pos = 0
        self.size = 0
        self.states = [None]*capacity
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = [None]*capacity
        self.dones = np.zeros(capacity, dtype=np.bool_)
        self.priorities = np.zeros(capacity, dtype=np.float32)

    def push(self, s, a, r, ns, d, td_error:float=None):
        idx = self.pos
        self.states[idx] = s
        self.actions[idx] = a
        self.rewards[idx] = r
        self.next_states[idx] = ns
        self.dones[idx] = d
        if td_error is None:
            p = self.priorities.max() if self.size>0 else 1.0
        else:
            p = (abs(td_error) + self.eps)
        self.priorities[idx] = p
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size:int):
        if self.size == 0:
            raise ValueError("Empty buffer")
        prios = self.priorities[:self.size] ** self.alpha
        probs = prios / prios.sum()
        idxs = np.random.choice(self.size, batch_size, p=probs)
        self.beta = min(1.0, self.beta + self.beta_increment)
        weights = (self.size * probs[idxs]) ** (-self.beta)
        weights = weights / weights.max()
        batch = dict(
            idxs=idxs,
            states=[self.states[i] for i in idxs],
            actions=self.actions[idxs],
            rewards=self.rewards[idxs],
            next_states=[self.next_states[i] for i in idxs],
            dones=self.dones[idxs],
            weights=weights.astype(np.float32),
        )
        return batch

    def update_priorities(self, idxs, td_errors):
        for i, td in zip(idxs, td_errors):
            self.priorities[i] = float(abs(td) + self.eps)
