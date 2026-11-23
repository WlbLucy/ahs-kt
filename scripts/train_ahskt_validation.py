import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _normalize_positive_int_env(var_name):
    value = os.environ.get(var_name)
    if value is None:
        return
    try:
        if int(value) <= 0:
            os.environ.pop(var_name, None)
    except ValueError:
        os.environ.pop(var_name, None)


def main():
    parser = argparse.ArgumentParser(description="Train AHS-KT.")
    parser.add_argument("--config", required=True, help="Path to a JSON config file.")
    parser.add_argument("--demo", action="store_true", help="Force synthetic demo mode.")
    parser.add_argument("--cpu-only", action="store_true", help="Run on CPU only.")
    args = parser.parse_args()

    if args.demo or args.cpu_only or os.environ.get("AHSKT_FORCE_CPU", "0") == "1":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    import tensorflow as tf

    if not (args.demo or args.cpu_only or os.environ.get("AHSKT_FORCE_CPU", "0") == "1"):
        for gpu_device in tf.config.list_physical_devices("GPU"):
            try:
                if os.environ.get("AHSKT_GPU_LIMIT_MIB"):
                    tf.config.set_logical_device_configuration(gpu_device, [tf.config.LogicalDeviceConfiguration(memory_limit=int(os.environ["AHSKT_GPU_LIMIT_MIB"]))])
                else:
                    tf.config.experimental.set_memory_growth(gpu_device, True)
            except RuntimeError:
                pass

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    from ahskt.config import load_config
    from ahskt.data.synthetic import generate_demo_bundles
    from ahskt.data.dataset import load_bundle_from_config
    from ahskt.models.ahs_kt import AHSKTModel
    from ahskt.training.engine import fit_and_evaluate

    config = load_config(args.config, project_root=PROJECT_ROOT)
    config.dataset.test_path = config.dataset.valid_path
    (config.output_root / "effective_config.json").write_text(Path(args.config).read_text())

    random.seed(config.seed)
    np.random.seed(config.seed)
    tf.random.set_seed(config.seed)

    if getattr(config.training, "deterministic", True):
        os.environ["TF_DETERMINISTIC_OPS"] = "1"

    # Clear invalid inherited OpenMP settings to avoid noisy libgomp warnings.
    _normalize_positive_int_env("OMP_NUM_THREADS")

    if args.demo or config.dataset.mode == "demo":
        train_bundle, valid_bundle, test_bundle = generate_demo_bundles(config)
    else:
        train_bundle, valid_bundle, test_bundle = load_bundle_from_config(config)

    model = AHSKTModel(config.model)
    metrics_summary = fit_and_evaluate(
        model=model,
        train_bundle=train_bundle,
        valid_bundle=valid_bundle,
        test_bundle=test_bundle,
        config=config,
    )

    metrics_summary['validation_metrics_after_restore'] = metrics_summary.pop('test_metrics', None)
    metrics_summary['selection_protocol'] = 'validation only; test file never loaded'
    metrics_path = config.output_root / f"{config.task_name}_metrics.json"
    metrics_path.write_text(json.dumps(metrics_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"saved metrics to {metrics_path}")
    print(json.dumps(metrics_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
