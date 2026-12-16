"""CPU regression checks against real bundled robomimic networks."""

from collections import OrderedDict
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from robomimic.algo import algo_factory, RolloutPolicy
from robomimic.config import config_factory
from robomimic.utils import file_utils as FileUtils, obs_utils as ObsUtils

from backend.common.robomimic_policy import FlowMatchingBCPolicy, RobomimicPolicyAdapter
from backend.common.robomimic_obs import get_robomimic_obs, get_robomimic_obs_img


SHAPES = OrderedDict(robot0_eef_pos=(3,), robot0_eef_quat=(4,),
                     robot0_gripper_qpos=(2,), object=(10,))


def make_gmm(rnn=False, open_loop=False):
    config = config_factory("bc")
    config.algo.gmm.enabled = True
    config.algo.gmm.low_noise_eval = False
    config.algo.actor_layer_dims = (16,)
    config.algo.rnn.enabled = rnn
    config.algo.rnn.hidden_dim = 16
    config.algo.rnn.num_layers = 1
    config.algo.rnn.horizon = 3
    config.algo.rnn.open_loop = open_loop
    ObsUtils.initialize_obs_utils_with_config(config)
    model = algo_factory("bc", config, SHAPES, 7, torch.device("cpu"))
    return config, RolloutPolicy(model)


class RobomimicCompatTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        self.obs = {k: np.zeros(s, dtype=np.float32) for k, s in SHAPES.items()}

    def test_action_only_uses_upstream_signature(self):
        for rnn in (False, True):
            with self.subTest(rnn=rnn):
                _, policy = make_gmm(rnn)
                adapter = RobomimicPolicyAdapter(policy)
                adapter.start_episode()
                action = adapter(self.obs, log_prob=False)
                self.assertEqual(action.shape, (7,))
                self.assertTrue(np.isfinite(action).all())

    def test_rnn_density_matches_carried_state_and_resets(self):
        for open_loop in (False, True):
            with self.subTest(open_loop=open_loop):
                _, policy = make_gmm(True, open_loop)
                adapter = RobomimicPolicyAdapter(policy, require_density=True)
                adapter.start_episode()
                for step in range(7):  # crosses two RNN horizon boundaries
                    obs = {k: v + step for k, v in self.obs.items()}
                    algo = policy.policy
                    prepared = policy._prepare_observation(obs)
                    hidden = deepcopy(algo._rnn_hidden_state)
                    reset = hidden is None or algo._rnn_counter % algo._rnn_horizon == 0
                    if reset:
                        hidden = algo.nets["policy"].get_rnn_init_state(1, algo.device)
                    obs_to_use = prepared
                    if open_loop and not reset:
                        obs_to_use = algo._open_loop_obs
                    with torch.no_grad():
                        dist, expected_hidden = algo.nets["policy"].forward_train_step(
                            obs_to_use, rnn_state=hidden
                        )
                    action, logp, entropy = adapter(obs, log_prob=True)
                    expected_logp = dist.log_prob(torch.from_numpy(action)[None])
                    np.testing.assert_allclose(logp, expected_logp.numpy(), rtol=1e-5)
                    for actual, expected in zip(algo._rnn_hidden_state, expected_hidden):
                        torch.testing.assert_close(actual, expected)
                    self.assertEqual(algo._rnn_counter, step + 1)
                    self.assertEqual(entropy.shape, (1,))
                    self.assertTrue(np.isfinite(entropy).all())
                adapter.start_episode()
                self.assertEqual(policy.policy._rnn_counter, 0)
                self.assertIsNone(policy.policy._rnn_hidden_state)

    def test_legacy_mode_preserves_old_two_pass_scoring(self):
        for rnn in (False, True):
            with self.subTest(rnn=rnn):
                _, policy = make_gmm(rnn)
                _, reference = make_gmm(rnn)
                reference.policy.deserialize(deepcopy(policy.policy.serialize()))
                adapter = RobomimicPolicyAdapter(policy, fix_logprob_entropy=False)
                adapter.start_episode()
                reference.start_episode()
                for step in range(4):
                    obs = {k: v + step for k, v in self.obs.items()}
                    prepared = reference._prepare_observation(obs)
                    net = reference.policy.nets["policy"]
                    torch.manual_seed(100 + step)
                    with torch.no_grad():
                        if rnn:
                            expected_action = reference.policy.get_action(prepared)
                            dist = net.forward_train({k: v[:, None] for k, v in prepared.items()})
                        else:
                            dist = net.forward_train(prepared)
                            expected_action = reference.policy.get_action(prepared)
                        expected_logp = dist.log_prob(expected_action).clamp(-100, 1e20)
                        w = dist.mixture_distribution.probs
                        variance = dist.component_distribution.base_dist.variance.mean(-1)
                        expected_entropy = -(w * w.clamp_min(1e-20).log()).sum(-1)
                        expected_entropy += (w * (0.5 * torch.log2(
                            2 * torch.e * torch.pi * variance + 1e-10))).sum(-1)
                    torch.manual_seed(100 + step)
                    actual = adapter(obs, log_prob=True)
                    for value, expected in zip(actual, (expected_action, expected_logp, expected_entropy)):
                        np.testing.assert_allclose(value, expected.numpy().reshape(value.shape), rtol=1e-5)

    def test_checkpoint_file_reload_and_separate_eval_state(self):
        config, policy = make_gmm(True)
        ckpt = dict(algo_name="bc", config=config.dump(), model=policy.policy.serialize(),
                    shape_metadata=dict(all_shapes=SHAPES, ac_dim=7))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic_gmm.pth"
            torch.save(ckpt, path)
            loaded, _ = FileUtils.policy_from_checkpoint(ckpt_path=str(path), device=torch.device("cpu"))
            evaluated, _ = FileUtils.policy_from_checkpoint(ckpt_path=str(path), device=torch.device("cpu"))
        train = RobomimicPolicyAdapter(loaded, require_density=True)
        evaluate = RobomimicPolicyAdapter(evaluated, require_density=True)
        train.start_episode()
        evaluate.start_episode()
        train(self.obs, log_prob=True)
        hidden = deepcopy(loaded.policy._rnn_hidden_state)
        for _ in range(3):
            evaluate(self.obs, log_prob=True)
        self.assertEqual(loaded.policy._rnn_counter, 1)
        for actual, expected in zip(loaded.policy._rnn_hidden_state, hidden):
            torch.testing.assert_close(actual, expected)

    def test_flow_actions_keep_chunks_and_density_is_explicitly_unsupported(self):
        config = config_factory("flow_policy")
        config.algo.unet.down_dims = (16, 32, 64)
        config.algo.unet.diffusion_step_embed_dim = 16
        config.algo.flow.num_inference_timesteps = 2
        config.algo.ema.enabled = False
        with config.values_unlocked():
            config.algo.optim_params.policy["num_train_batches"] = 2
            config.algo.optim_params.policy["num_epochs"] = 2
        ObsUtils.initialize_obs_utils_with_config(config)
        model = algo_factory("flow_policy", config, SHAPES, 7, torch.device("cpu"))
        adapter = RobomimicPolicyAdapter(RolloutPolicy(model))
        adapter.start_episode()
        action = adapter(self.obs)
        self.assertEqual(action.shape, (7,))
        self.assertEqual(len(model.action_queue), 7)
        self.assertTrue(np.isfinite(action).all())
        with self.assertRaisesRegex(NotImplementedError, "probability estimator"):
            adapter(self.obs, log_prob=True)
        self.assertEqual(len(model.action_queue), 7)
        adapter(self.obs)
        self.assertEqual(len(model.action_queue), 6)
        adapter.start_episode()
        self.assertEqual(len(model.action_queue), 0)

        fmp_query = FlowMatchingBCPolicy(RolloutPolicy(model))
        fmp_query.start_episode()
        action, log_prob, entropy = fmp_query(self.obs, log_prob=True)
        self.assertEqual(action.shape, (7,))
        self.assertEqual((log_prob, entropy), (0.0, 0.0))
        self.assertEqual(len(model.action_queue), 7)

    def test_normalized_action_density_requires_explicit_handling(self):
        _, policy = make_gmm()
        policy.action_normalization_stats = {"actions": {"offset": np.zeros((1, 7))}}
        with self.assertRaisesRegex(NotImplementedError, "density transformation"):
            RobomimicPolicyAdapter(policy, require_density=True)

    def test_diagnostic_cli_writes_real_checkpoint_and_failure_reports(self):
        config, policy = make_gmm(True)
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory / "gmm.pth"
            report = directory / "report.json"
            torch.save(dict(algo_name="bc", config=config.dump(),
                            model=policy.policy.serialize(),
                            shape_metadata=dict(all_shapes=SHAPES, ac_dim=7)), path)
            cmd = [sys.executable, str(root / "scripts/compat/check_robomimic.py"),
                   "--checkpoint", str(path), "--density", "--report", str(report)]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(report.read_text())
            self.assertEqual(data["status"], "checkpoint_query_passed")
            self.assertEqual(data["checkpoint"]["algorithm"], "bc")
            self.assertEqual(len(data["checkpoint"]["sha256"]), 64)
            cmd[cmd.index(str(path))] = str(directory / "missing.pth")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(json.loads(report.read_text())["status"], "failed")

    def test_observation_mapping_preserves_order_and_raw_pixels(self):
        state = np.arange(19, dtype=np.float32)
        raw = get_robomimic_obs(state)
        np.testing.assert_array_equal(np.concatenate(list(raw.values())), state)
        image = np.full((32, 32, 3), 255, dtype=np.uint8)
        raw = get_robomimic_obs_img(dict(state=state, front=image, wrist=image))
        self.assertIs(raw["agentview_image"], image)
        ObsUtils.initialize_obs_utils_with_obs_specs({"obs": {
            "low_dim": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"],
            "rgb": ["agentview_image", "robot0_eye_in_hand_image"],
        }})
        # Use the real upstream preparation method; no visual network is needed.
        class CPUModel:
            device = torch.device("cpu")
        prepared = RolloutPolicy(CPUModel())._prepare_observation(raw)
        self.assertEqual(prepared["agentview_image"].shape, (1, 3, 32, 32))
        torch.testing.assert_close(prepared["agentview_image"], torch.ones(1, 3, 32, 32))


if __name__ == "__main__":
    unittest.main()
