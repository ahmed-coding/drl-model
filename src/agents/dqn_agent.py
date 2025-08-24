import numpy as np
import tensorflow as tf
from collections import deque
from src.models.networks import QNetwork
from src.models.replay_buffers import PERBuffer


class DQNAgent:
    def __init__(self, obs_shape, n_actions, arch="mlp", window=32,
                 dueling=False, noisy=False, double=True, per=True,
                 gamma=0.99, lr=1e-4, batch_size=64, buffer_size=100_000):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.double = double
        self.arch = arch
        self.window = window
        self.noisy = noisy
        self.policy_net = QNetwork(
            obs_shape, n_actions, arch=arch, window=window, dueling=dueling)
        self.target_net = QNetwork(
            obs_shape, n_actions, arch=arch, window=window, dueling=dueling)
        self.target_net.set_weights(self.policy_net.get_weights())
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
        self.per = per
        if per:
            self.memory = PERBuffer(buffer_size)
        else:
            self.memory = deque(maxlen=buffer_size)
        self.loss_fn = tf.keras.losses.Huber(
            reduction=tf.keras.losses.Reduction.NONE)

    def select_action(self, state, epsilon=0.05):
        q_values = self.policy_net(tf.convert_to_tensor(
            state[None, :], dtype=tf.float32))
        action = tf.argmax(q_values, axis=1).numpy()[0]
        if not self.noisy and np.random.rand() < epsilon:
            action = np.random.randint(self.n_actions)
        return action

    def push(self, s, a, r, ns, d):
        if self.per:
            self.memory.push(s, a, r, ns, d)
        else:
            self.memory.append((s, a, r, ns, d))

    def sample_batch(self):
        if self.per:
            batch = self.memory.sample(self.batch_size)
            s = tf.convert_to_tensor(batch["states"], dtype=tf.float32)
            ns = tf.convert_to_tensor(batch["next_states"], dtype=tf.float32)
            a = tf.convert_to_tensor(batch["actions"], dtype=tf.int32)[:, None]
            r = tf.convert_to_tensor(
                batch["rewards"], dtype=tf.float32)[:, None]
            d = tf.convert_to_tensor(batch["dones"], dtype=tf.float32)[:, None]
            w = tf.convert_to_tensor(
                batch["weights"], dtype=tf.float32)[:, None]
            return s, a, r, ns, d, w, batch["idxs"]
        else:
            import random
            batch = random.sample(self.memory, self.batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
            s = tf.convert_to_tensor(states, dtype=tf.float32)
            ns = tf.convert_to_tensor(next_states, dtype=tf.float32)
            a = tf.convert_to_tensor(actions, dtype=tf.int32)[:, None]
            r = tf.convert_to_tensor(rewards, dtype=tf.float32)[:, None]
            d = tf.convert_to_tensor(dones, dtype=tf.float32)[:, None]
            w = tf.ones_like(r)
            return s, a, r, ns, d, w, None

    def train_step(self):
        if (self.per and self.memory.size < self.batch_size) or (not self.per and len(self.memory) < self.batch_size):
            return None
        s, a, r, ns, d, w, idxs = self.sample_batch()
        with tf.GradientTape() as tape:
            q = tf.gather_nd(self.policy_net(s), a, batch_dims=1)
            if self.double:
                next_actions = tf.argmax(self.policy_net(ns), axis=1)[:, None]
                next_q = tf.gather_nd(self.target_net(
                    ns), next_actions, batch_dims=1)
            else:
                next_q = tf.reduce_max(
                    self.target_net(ns), axis=1, keepdims=True)
            target = r + (1 - d) * self.gamma * next_q
            td_error = target - q
            loss = tf.reduce_mean(self.loss_fn(target, q) * w)
        grads = tape.gradient(loss, self.policy_net.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.policy_net.trainable_variables))
        if self.per:
            self.memory.update_priorities(
                idxs, tf.abs(td_error).numpy().flatten())
        return float(loss.numpy())

    def update_target(self):
        self.target_net.set_weights(self.policy_net.get_weights())
        s, a, r, ns, d, w, idxs = self.sample_batch()
        q = self.policy_net(s).gather(1, a)
        with tf.no_grad():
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
        tf.clip_by_global_norm(self.policy_net.trainable_variables(), 5.0)
        self.optimizer.step()
        if self.per:
            self.memory.update_priorities(
                idxs, td_error.detach().cpu().numpy().flatten())
        return float(loss.item())

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def load_models(self, actor_path, critic_path):
        """Load actor and critic models from disk"""
        from src.models.networks import QNetwork  # Import QNetwork to register it as a custom object
        custom_objects = {"QNetwork": QNetwork}  # Register custom objects
        self.policy_net = tf.keras.models.load_model(
            actor_path, custom_objects=custom_objects)
        self.target_net = tf.keras.models.load_model(
            critic_path, custom_objects=custom_objects)
