"""Check imports, a trusted checkpoint, and optional short simulator rollouts.

Run in an allocated compute session; this script never submits training jobs.
"""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "robomimic"), str(ROOT)]


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run(args, report):
    import numpy as np
    import torch
    import robomimic
    from robomimic.utils import file_utils as FileUtils, obs_utils as ObsUtils
    from backend.common.robomimic_policy import RobomimicPolicyAdapter

    source = Path(robomimic.__file__).resolve()
    expected = ROOT / "robomimic/robomimic/__init__.py"
    report["runtime"] = dict(
        python=sys.version, platform=platform.platform(), executable=sys.executable,
        robomimic_source=str(source), robomimic_version=robomimic.__version__,
        versions={name: package_version(name) for name in (
            "robomimic", "robosuite", "mujoco", "torch", "torchvision", "numpy",
            "diffusers", "huggingface-hub", "jax", "flax",
        )},
    )
    report["framework_provenance"] = json.loads((ROOT / "docs/robomimic_upstream.json").read_text())
    if source != expected or robomimic.__version__ != "0.5.0":
        raise RuntimeError("The intended bundled robomimic 0.5.0 source was not imported.")
    installed = package_version("robomimic")
    if installed is not None and installed != "0.5.0":
        raise RuntimeError(
            f"Installed robomimic metadata is {installed}, but source is 0.5.0. "
            "Reinstall ./robomimic in the separate compatibility environment."
        )
    report["status"] = "imports_passed"
    if not args.checkpoint:
        return

    path = args.checkpoint.expanduser().resolve(strict=True)
    report["checkpoint"] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    policy, ckpt = FileUtils.policy_from_checkpoint(
        ckpt_path=str(path), device=torch.device(args.device)
    )
    adapter = RobomimicPolicyAdapter(policy, require_density=args.density)
    report["checkpoint"]["algorithm"] = ckpt["algo_name"]
    report["checkpoint"]["shape_metadata"] = ckpt["shape_metadata"]

    def checked_action(obs):
        if args.density:
            action, logp, entropy = adapter(obs, log_prob=True)
            if logp.shape != (1,) or entropy.shape != (1,):
                raise ValueError("Density outputs must both have shape (1,).")
            if not np.isfinite(logp).all() or not np.isfinite(entropy).all():
                raise ValueError("Density query produced a non-finite value.")
        else:
            action = adapter(obs)
        if action.shape != (ckpt["shape_metadata"]["ac_dim"],) or not np.isfinite(action).all():
            raise ValueError("Policy action has the wrong shape or contains non-finite values.")
        return action

    # File loading and synthetic inputs exercise interfaces, not policy quality.
    obs = {}
    for key, shape in ckpt["shape_metadata"]["all_shapes"].items():
        shape = tuple(shape)
        if ObsUtils.key_is_obs_modality(key, "rgb") or ObsUtils.key_is_obs_modality(key, "depth"):
            shape = (shape[1], shape[2], shape[0])
            obs[key] = np.zeros(shape, dtype=np.uint8 if ObsUtils.key_is_obs_modality(key, "rgb") else np.float32)
        else:
            obs[key] = np.zeros(shape, dtype=np.float32)
    adapter.start_episode()
    checked_action(obs)
    report["status"] = "checkpoint_query_passed"
    if not args.rollouts:
        return

    env = None
    report["rollouts"] = []
    try:
        env, _ = FileUtils.env_from_checkpoint(
            ckpt_dict=ckpt, render=False, render_offscreen=False
        )
        for index in range(args.rollouts):
            np.random.seed(args.seed + index)
            torch.manual_seed(args.seed + index)
            adapter.start_episode()
            obs = env.reset()
            total_reward = 0.0
            for step in range(args.horizon):
                obs, reward, done, _ = env.step(checked_action(obs))
                total_reward += float(reward)
                if done:
                    break
            report["rollouts"].append(dict(
                seed=args.seed + index, steps=step + 1, total_reward=total_reward,
                success=bool(env.is_success()["task"]),
            ))
        report["status"] = "short_rollouts_passed"
    finally:
        if env is not None:
            # robomimic EnvBase does not promise a close() method.
            close = getattr(env, "close", None)
            if close is not None:
                close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Trusted local policy checkpoint")
    parser.add_argument("--density", action="store_true", help="Check GMM action/log-prob/entropy")
    parser.add_argument("--rollouts", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--report", type=Path, default=Path("results/compat/check.json"))
    args = parser.parse_args()
    if args.rollouts < 0 or args.horizon < 1:
        parser.error("rollouts must be nonnegative and horizon must be positive")
    if (args.rollouts or args.density) and not args.checkpoint:
        parser.error("--rollouts and --density require --checkpoint")
    report = {"status": "not_started", "scope": "robomimic interfaces; no Q2RL optimizer updates"}
    try:
        run(args, report)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['status']}: {args.report.resolve()}")
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
