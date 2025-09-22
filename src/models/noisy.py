import tensorflow as tf
from tensorflow.keras.layers import Layer
import math


class NoisyLinear(Layer):
    """
    NoisyNet Linear layer (Fortunato et al.)
    """

    def __init__(self, in_features, out_features, sigma_init=0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sigma_init = sigma_init

    def build(self, input_shape):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu = self.add_weight(
            shape=(self.in_features, self.out_features),
            initializer=tf.keras.initializers.RandomUniform(
                -mu_range, mu_range),
            trainable=True,
            name="weight_mu"
        )
        self.weight_sigma = self.add_weight(
            shape=(self.in_features, self.out_features),
            initializer=tf.keras.initializers.Constant(
                self.sigma_init / math.sqrt(self.in_features)),
            trainable=True,
            name="weight_sigma"
        )
        self.bias_mu = self.add_weight(
            shape=(self.out_features,),
            initializer=tf.keras.initializers.RandomUniform(
                -mu_range, mu_range),
            trainable=True,
            name="bias_mu"
        )
        self.bias_sigma = self.add_weight(
            shape=(self.out_features,),
            initializer=tf.keras.initializers.Constant(
                self.sigma_init / math.sqrt(self.out_features)),
            trainable=True,
            name="bias_sigma"
        )

    def call(self, inputs, training=None):
        if training:
            weight_epsilon = tf.random.normal(
                (self.in_features, self.out_features))
            bias_epsilon = tf.random.normal((self.out_features,))
            weight = self.weight_mu + self.weight_sigma * weight_epsilon
            bias = self.bias_mu + self.bias_sigma * bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return tf.matmul(inputs, weight) + bias
