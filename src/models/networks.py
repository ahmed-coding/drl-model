import tensorflow as tf
from tensorflow.keras import layers, Model


def mlp_state_dim(window, feats=5):
    return window * feats


class MLPBody(tf.keras.Model):
    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.in_dim = in_dim  # Store input dimension for debugging
        self.net = tf.keras.Sequential([
            layers.Input(shape=(in_dim,)),  # Explicitly define input shape
            layers.Dense(hidden, activation='relu'),
            layers.Dense(hidden, activation='relu')
        ])

    def call(self, x):
        # Flatten input if necessary
        if len(x.shape) > 2:
            # Flatten to [batch_size, in_dim]
            x = tf.reshape(x, [tf.shape(x)[0], -1])
        return self.net(x)


class CNN1DBody(tf.keras.Model):
    def __init__(self, in_channels=5, seq_len=32):
        super().__init__()
        self.features = tf.keras.Sequential([
            layers.Conv1D(32, 5, padding='same', activation='relu'),
            layers.Conv1D(64, 5, padding='same', activation='relu'),
            layers.GlobalAveragePooling1D()
        ])

    def call(self, x):
        return self.features(x)


class CNN2DBody(tf.keras.Model):
    def __init__(self, in_channels=1, height=5, width=32):
        super().__init__()
        self.features = tf.keras.Sequential([
            layers.Conv2D(32, kernel_size=3, padding='same',
                          activation='relu'),
            layers.Conv2D(64, kernel_size=3, padding='same',
                          activation='relu'),
            layers.GlobalAveragePooling2D()
        ])

    def call(self, x):
        return self.features(x)


class QHead(tf.keras.Model):
    def __init__(self, body_output_dim, n_actions, dueling=False):
        super().__init__()
        self.dueling = dueling
        if dueling:
            self.value = tf.keras.Sequential([
                layers.Dense(128, activation='relu'),
                layers.Dense(1)
            ])
            self.adv = tf.keras.Sequential([
                layers.Dense(128, activation='relu'),
                layers.Dense(n_actions)
            ])
        else:
            self.q = tf.keras.Sequential([
                layers.Dense(128, activation='relu'),
                layers.Dense(n_actions)
            ])

    def call(self, z):
        if self.dueling:
            v = self.value(z)
            a = self.adv(z)
            q = v + a - tf.reduce_mean(a, axis=1, keepdims=True)
            return q
        else:
            return self.q(z)


class QNetwork(tf.keras.Model):
    def __init__(self, obs_shape, n_actions, arch="mlp", window=32, dueling=False):
        super().__init__()
        self.obs_shape = obs_shape
        self.n_actions = n_actions
        self.arch = arch
        self.window = window
        self.dueling = dueling

        if arch == "mlp":
            # Correctly calculate the input dimension for MLP
            in_dim = obs_shape[0] * obs_shape[1]
            self.body = MLPBody(in_dim)
            body_dim = 256
        elif arch == "cnn1d":
            self.body = CNN1DBody(in_channels=obs_shape[-1], seq_len=window)
            body_dim = 64
        elif arch == "cnn2d":
            self.body = CNN2DBody(
                in_channels=1, height=obs_shape[0], width=window)
            body_dim = 64
        else:
            raise ValueError("Unknown arch")
        self.head = QHead(body_dim, n_actions, dueling=dueling)

    def call(self, x):
        z = self.body(x)
        return self.head(z)

    def get_config(self):
        """Return the configuration of the QNetwork for serialization."""
        return {
            "obs_shape": self.obs_shape,
            "n_actions": self.n_actions,
            "arch": self.arch,
            "window": self.window,
            "dueling": self.dueling
        }

    @classmethod
    def from_config(cls, config):
        """Create a QNetwork instance from its configuration."""
        return cls(**config)
