"""行为感知遗忘门（Behavior-Aware Forgetting Gate, BAFG）。

论文第 3 章的「行为感知遗忘门」在早期实现里只以 GRU 自带的更新门近似承担，
无法把「遗忘强度受哪些行为影响」单独拆出来看。本模块补上一个显式门：

    r_t = σ(W_r x_t + U_r h_{t-1})                      # 复位门，标准 GRU
    c_t = tanh(W_c x_t + U_c (r_t ⊙ h_{t-1}))           # 候选知识状态
    f_t = σ(W_f [x_t ; b_t] + U_f h_{t-1})              # 遗忘门，显式读行为特征
    h_t = f_t ⊙ h_{t-1} + (1 - f_t) ⊙ c_t

其中 b_t = (attempts_t, hints_t, speed_t, difficulty_t) 为本步的原始行为与难度，
f_t 越大表示越倾向于保留旧知识状态（学得慢、需要更多时间维持），
越小表示越倾向于用当前交互覆盖旧状态（快速作答且答对，说明已掌握）。

与 GRU 的差别只有一处：GRU 的 f_t 只由 (x_t, h_{t-1}) 决定，
这里额外把行为特征拼进门的输入，使「遗忘」本身可被行为解释、也可被单独读取分析。
"""

import tensorflow as tf


class BehaviorForgetCell(tf.keras.layers.AbstractRNNCell):
    """带行为感知遗忘门的循环单元。输入为 [x_t ; b_t] 的拼接向量。"""

    def __init__(self, units, behavior_dim=4, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.behavior_dim = int(behavior_dim)
        self.last_forget_values = None

    @property
    def state_size(self):
        return self.units

    @property
    def output_size(self):
        return self.units

    def build(self, input_shape):
        total_dim = int(input_shape[-1])
        hidden_dim = total_dim - self.behavior_dim
        if hidden_dim <= 0:
            raise ValueError(
                f"输入维度 {total_dim} 必须大于 behaviour_dim {self.behavior_dim}"
            )
        self.hidden_dim = hidden_dim

        self.reset_kernel = self.add_weight(
            name="reset_kernel", shape=(hidden_dim, self.units), initializer="glorot_uniform"
        )
        self.reset_recurrent = self.add_weight(
            name="reset_recurrent", shape=(self.units, self.units), initializer="orthogonal"
        )
        self.candidate_kernel = self.add_weight(
            name="candidate_kernel", shape=(hidden_dim, self.units), initializer="glorot_uniform"
        )
        self.candidate_recurrent = self.add_weight(
            name="candidate_recurrent", shape=(self.units, self.units), initializer="orthogonal"
        )
        # 遗忘门：难度条件来自行为向量的最后一个维度，故输入为 [x_t ; b_t]
        self.forget_kernel = self.add_weight(
            name="forget_kernel", shape=(total_dim, self.units), initializer="glorot_uniform"
        )
        self.forget_recurrent = self.add_weight(
            name="forget_recurrent", shape=(self.units, self.units), initializer="orthogonal"
        )
        self.forget_bias = self.add_weight(
            name="forget_bias",
            shape=(self.units,),
            initializer=tf.keras.initializers.Constant(1.0),  # 初始偏向记忆，先学候选
        )
        # 最近一次前向的遗忘门取值，供第 4 章「遗忘强度—难度」分析直接读取
        self.last_forget_values = None
        self.built = True

    def call(self, inputs, states, training=None):
        h_prev = states[0]
        x_t = inputs[..., : self.hidden_dim]
        b_t = inputs[..., self.hidden_dim :]

        r_t = tf.sigmoid(
            tf.matmul(x_t, self.reset_kernel) + tf.matmul(h_prev, self.reset_recurrent)
        )
        c_t = tf.tanh(
            tf.matmul(x_t, self.candidate_kernel)
            + tf.matmul(r_t * h_prev, self.candidate_recurrent)
        )
        f_t = tf.sigmoid(
            tf.matmul(inputs, self.forget_kernel)
            + tf.matmul(h_prev, self.forget_recurrent)
            + self.forget_bias
        )
        h_t = f_t * h_prev + (1.0 - f_t) * c_t
        self.last_forget_values = f_t
        return h_t, [h_t]

    def get_config(self):
        config = {"units": self.units, "behavior_dim": self.behavior_dim}
        base = super().get_config()
        base.update(config)
        return base


def build_forget_encoder(hidden_dim, behavior_dim=4, name="behavior_forget_encoder"):
    """包装成可直接替换 GRU 的 RNN 层（返回整段序列）。"""
    return tf.keras.layers.RNN(
        BehaviorForgetCell(hidden_dim, behavior_dim=behavior_dim),
        return_sequences=True,
        name=name,
    )
