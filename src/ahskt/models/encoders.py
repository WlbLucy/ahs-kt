import tensorflow as tf


class DifficultyEncoder(tf.keras.layers.Layer):
    def __init__(self, model_config):
        super().__init__()
        self.question_difficulty_embedding = tf.keras.layers.Embedding(
            input_dim=model_config.num_question_difficulty + 1,
            output_dim=model_config.difficulty_dim,
            embeddings_initializer=tf.keras.initializers.GlorotNormal(),
        )
        self.concept_difficulty_embedding = tf.keras.layers.Embedding(
            input_dim=model_config.num_concept_difficulty + 1,
            output_dim=model_config.difficulty_dim,
            embeddings_initializer=tf.keras.initializers.GlorotNormal(),
        )
        self.projection = tf.keras.layers.Dense(model_config.difficulty_dim, activation="relu")
        self.normalization = tf.keras.layers.LayerNormalization()

    def call(self, question_difficulty, concept_difficulty, training=False):
        question_emb = self.question_difficulty_embedding(question_difficulty, training=training)
        concept_emb = self.concept_difficulty_embedding(concept_difficulty, training=training)
        difficulty_state = tf.concat([question_emb, concept_emb], axis=-1)
        difficulty_state = self.projection(difficulty_state, training=training)
        return self.normalization(difficulty_state, training=training)


class BehaviorEncoder(tf.keras.layers.Layer):
    """学习行为特征编码器。

    两种工作模式（由 ``behavior_attention_mode`` 控制）：

    ``"feature_attention"``（默认）
        将 Attempts / Hints / Speed 三个行为维度分别投影为行为 token，
        以当前题目难度表示为 query、行为 token 为 key 计算 3 路 softmax 权重，
        再对 value 加权求和得到行为表示。输出权重 α_A / α_H / α_S 是一个
        (batch, seq_len, 3) 的张量，可直接用于「行为权重—难度」的可解释性分析，
        即开题报告中 AFFM 的设计意图。

    ``"stack"``
        旧版实现：三个标量拼接后一次性 Dense，行为维度在进入网络第一步即被混合，
        无法拆出单维权重，仅用于复现历史实验结果。
    """

    FEATURE_NAMES = ("attempts", "hints", "speed")

    def __init__(self, model_config):
        super().__init__()
        self.use_behavior_cluster = bool(model_config.use_behavior_cluster)
        self.behavior_condition_on_difficulty = bool(model_config.behavior_condition_on_difficulty)
        self.use_relative_speed = bool(getattr(model_config, "use_relative_speed", True))
        self.use_soft_behavior_prototypes = bool(getattr(model_config, "use_soft_behavior_prototypes", True))
        self.num_behavior_clusters = int(model_config.num_behavior_clusters)
        self.behavior_dim = int(model_config.behavior_dim)
        self.attention_mode = str(getattr(model_config, "behavior_attention_mode", "feature_attention"))
        self.attention_temperature = float(getattr(model_config, "behavior_attention_temperature", 1.0))
        self.use_attention_prior = bool(getattr(model_config, "behavior_attention_use_prior", True))

        self.cluster_embedding = None
        if self.use_behavior_cluster:
            self.cluster_embedding = tf.keras.layers.Embedding(
                input_dim=model_config.num_behavior_clusters,
                output_dim=model_config.behavior_dim,
                embeddings_initializer=tf.keras.initializers.GlorotNormal(),
            )

        if self.attention_mode == "feature_attention":
            # 每个行为维度单独投影，避免三个特征在第一步就被混合
            self.attempts_projection = tf.keras.layers.Dense(self.behavior_dim, activation="tanh")
            self.hints_projection = tf.keras.layers.Dense(self.behavior_dim, activation="tanh")
            self.speed_projection = tf.keras.layers.Dense(self.behavior_dim, activation="tanh")
            # key 以 (行为 token, 难度表示) 拼接为输入，使权重显式依赖题目难度
            self.feature_key_projection = tf.keras.layers.Dense(self.behavior_dim)
            self.feature_value_projection = tf.keras.layers.Dense(self.behavior_dim)
            self.difficulty_key_projection = tf.keras.layers.Dense(self.behavior_dim, activation="tanh")
            self.attention_scale = tf.keras.layers.Dense(1)
            if self.use_attention_prior:
                self.attention_prior = self.add_weight(
                    name="behavior_attention_prior",
                    shape=(len(self.FEATURE_NAMES),),
                    initializer="zeros",
                    trainable=True,
                )
            else:
                self.attention_prior = None
        else:
            self.numeric_projection = tf.keras.layers.Dense(model_config.behavior_dim, activation="relu")

        self.behavior_projection = tf.keras.layers.Dense(model_config.behavior_dim, activation="relu")
        self.gate_projection = tf.keras.layers.Dense(model_config.behavior_dim, activation="sigmoid")
        self.normalization = tf.keras.layers.LayerNormalization()
        self.difficulty_alignment = None
        if self.behavior_condition_on_difficulty and int(model_config.difficulty_dim) != self.behavior_dim:
            self.difficulty_alignment = tf.keras.layers.Dense(self.behavior_dim, use_bias=False)


        # 最近一次前向传播中计算得到的行为权重，形状 (batch, seq_len, 3)
        # 推理（eager）模式下可直接读取，用于第 4 章的行为权重分析
        self.last_attention_weights = None

    def _cluster_state(self, behavior_cluster, behavior_soft_membership, training=False):
        if not self.use_behavior_cluster or self.cluster_embedding is None:
            return None

        hard_cluster_state = self.cluster_embedding(behavior_cluster, training=training)
        if not self.use_soft_behavior_prototypes or behavior_soft_membership is None:
            return hard_cluster_state

        prototype_indices = tf.range(self.num_behavior_clusters, dtype=tf.int32)
        prototype_embeddings = self.cluster_embedding(prototype_indices, training=training)
        soft_cluster_state = tf.linalg.matmul(behavior_soft_membership, prototype_embeddings)
        soft_available = tf.cast(
            tf.reduce_sum(tf.abs(behavior_soft_membership), axis=-1, keepdims=True) > 0.0,
            soft_cluster_state.dtype,
        )
        return soft_available * soft_cluster_state + (1.0 - soft_available) * hard_cluster_state

    def _speed_inputs(self, speed, speed_relative_student, speed_relative_question):
        if not self.use_relative_speed:
            # 与另外两路 token 对齐：必须是 (batch, seq_len, 1)，
            # 否则 speed_projection 输出 (batch, seq_len, dim) 与 (batch, dim) 无法 stack
            return tf.expand_dims(speed, -1)
        if speed_relative_student is None:
            speed_relative_student = tf.zeros_like(speed)
        if speed_relative_question is None:
            speed_relative_question = tf.zeros_like(speed)
        return tf.stack([speed, speed_relative_student, speed_relative_question], axis=-1)

    def _feature_tokens(self, attempts, hints, speed, speed_relative_student, speed_relative_question, training=False):
        """把三个行为维度分别编码为独立 token，形状 (batch, seq_len, 3, behavior_dim)。"""
        attempts_token = self.attempts_projection(tf.expand_dims(attempts, -1), training=training)
        hints_token = self.hints_projection(tf.expand_dims(hints, -1), training=training)
        speed_token = self.speed_projection(
            self._speed_inputs(speed, speed_relative_student, speed_relative_question),
            training=training,
        )
        return tf.stack([attempts_token, hints_token, speed_token], axis=2)

    def _attention_state(self, feature_tokens, difficulty_state, training=False):
        """难度条件化的三维行为注意力：AFFM 的可解释实现。

        返回 (batch, seq_len, behavior_dim) 的行为表示，同时把
        (batch, seq_len, 3) 的 softmax 权重写入 ``self.last_attention_weights``。
        """
        batch_size = tf.shape(feature_tokens)[0]
        sequence_length = tf.shape(feature_tokens)[1]

        flat_tokens = tf.reshape(feature_tokens, (-1, tf.shape(feature_tokens)[2], tf.shape(feature_tokens)[3]))
        num_features = tf.shape(flat_tokens)[1]
        token_dim = tf.shape(flat_tokens)[2]

        flat_difficulty = tf.reshape(difficulty_state, (-1, tf.shape(difficulty_state)[-1]))
        tiled_difficulty = tf.tile(tf.expand_dims(flat_difficulty, 1), [1, num_features, 1])

        keys = self.feature_key_projection(
            tf.concat([flat_tokens, tiled_difficulty], axis=-1), training=training
        )
        query = self.difficulty_key_projection(flat_difficulty, training=training)
        query = tf.expand_dims(query, -1)  # (N, d, 1)

        scores = tf.squeeze(tf.matmul(keys, query), axis=-1)  # (N, 3)
        scores = scores / max(self.attention_temperature, 1e-6)
        # 难度对该样本整体注意力分布的调制（决定「平均而言更看重哪个维度」）
        scores = scores + self.attention_scale(flat_difficulty, training=training)
        if self.attention_prior is not None:
            scores = scores + tf.expand_dims(self.attention_prior, 0)

        attention_weights = tf.nn.softmax(scores, axis=-1)  # (N, 3)
        values = self.feature_value_projection(flat_tokens, training=training)
        fused = tf.reduce_sum(tf.expand_dims(attention_weights, -1) * values, axis=1)
        fused = tf.reshape(fused, (batch_size, sequence_length, token_dim))

        self.last_attention_weights = tf.reshape(attention_weights, (batch_size, sequence_length, -1))
        return fused

    def call(
        self,
        attempts,
        hints,
        speed,
        behavior_cluster,
        difficulty_state,
        speed_relative_student=None,
        speed_relative_question=None,
        behavior_soft_membership=None,
        training=False,
    ):
        if self.attention_mode == "feature_attention":
            feature_tokens = self._feature_tokens(
                attempts,
                hints,
                speed,
                speed_relative_student,
                speed_relative_question,
                training=training,
            )
            numeric_state = self._attention_state(feature_tokens, difficulty_state, training=training)
        else:
            self.last_attention_weights = None
            numeric_parts = [attempts, hints, speed]
            if self.use_relative_speed:
                if speed_relative_student is None:
                    speed_relative_student = tf.zeros_like(speed)
                if speed_relative_question is None:
                    speed_relative_question = tf.zeros_like(speed)
                numeric_parts.extend([speed_relative_student, speed_relative_question])
            numeric_inputs = tf.stack(numeric_parts, axis=-1)
            numeric_state = self.numeric_projection(numeric_inputs, training=training)

        fusion_parts = [numeric_state]
        cluster_state = self._cluster_state(behavior_cluster, behavior_soft_membership, training=training)
        if cluster_state is not None:
            fusion_parts.append(cluster_state)
        behavior_state = self.behavior_projection(tf.concat(fusion_parts, axis=-1), training=training)
        behavior_state = self.normalization(behavior_state, training=training)
        if not self.behavior_condition_on_difficulty:
            return behavior_state
        if self.difficulty_alignment is not None:
            difficulty_state = self.difficulty_alignment(difficulty_state, training=training)
        gate = self.gate_projection(tf.concat([behavior_state, difficulty_state], axis=-1), training=training)
        return gate * behavior_state + (1.0 - gate) * difficulty_state

    def attention_summary(self):
        """返回最近一次前向的行为权重（numpy），便于分析脚本直接使用。"""
        if self.last_attention_weights is None:
            return None
        return self.last_attention_weights.numpy()
