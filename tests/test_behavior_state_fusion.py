import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import sys
import unittest
from pathlib import Path
import numpy as np
import tensorflow as tf
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ahskt.config import load_config
from ahskt.models.ahs_kt import AHSKTModel
from ahskt.data.synthetic import generate_demo_bundles

class BehaviorStateFusionTest(unittest.TestCase):
    def make(self, mode='add', behavior_dim=None):
        cfg = load_config(ROOT / 'configs/ahskt_demo.json', ROOT)
        cfg.model.use_target_interaction = True
        cfg.model.fusion_mode = 'late_residual'
        cfg.model.behavior_state_fusion = mode
        cfg.model.behavior_condition_on_difficulty = True
        if behavior_dim:
            cfg.model.behavior_dim = behavior_dim
        train, _, _ = generate_demo_bundles(cfg)
        batch = next(iter(train.to_tf_dataset(batch_size=3, shuffle=False, seed=cfg.seed)))
        return cfg, batch

    def test_default_residual_scale_preserves_aux_scale(self):
        cfg, _ = self.make('none')
        cfg.model.aux_residual_scale = 0.25
        self.assertEqual(AHSKTModel(cfg.model).behavior_residual_scale, 0.25)
        cfg.model.behavior_residual_scale = 0.5
        self.assertEqual(AHSKTModel(cfg.model).behavior_residual_scale, 0.5)

    def test_future_behavior_cannot_change_earlier_predictions(self):
        for mode, dim in [('none', None), ('add', None), ('gated', None), ('add', 64)]:
            cfg, batch = self.make(mode, dim)
            model = AHSKTModel(cfg.model)
            original = model(batch, training=False).numpy()
            changed = dict(batch)
            cut = min(4, original.shape[1] - 1)
            for key in ['attempts', 'hints', 'speed']:
                value = batch[key].numpy().copy()
                value[:, cut:] += 1
                changed[key] = tf.convert_to_tensor(value)
            actual = model(changed, training=False).numpy()
            np.testing.assert_allclose(original[:, :cut], actual[:, :cut], atol=1e-6)
            alpha = model.behavior_attention_weights()
            np.testing.assert_allclose(alpha.sum(-1), 1, atol=1e-6)

    def test_state_projection_receives_finite_nonzero_gradients(self):
        for mode in ['add', 'gated']:
            cfg, batch = self.make(mode)
            model = AHSKTModel(cfg.model)
            with tf.GradientTape() as tape:
                logits = model(batch, training=False)
                loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.cast(batch['responses'][:, 1:], tf.float32), logits=logits[:, :-1]))
            variables = model.state_behavior_projection.trainable_variables
            grads = tape.gradient(loss, variables)
            self.assertTrue(all(g is not None for g in grads))
            self.assertTrue(all(bool(tf.reduce_all(tf.math.is_finite(g))) for g in grads))
            self.assertGreater(sum(float(tf.reduce_sum(tf.abs(g))) for g in grads), 0)

if __name__ == '__main__':
    unittest.main()
