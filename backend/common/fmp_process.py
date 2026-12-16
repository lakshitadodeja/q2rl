"""Run frozen FMP inference in a fresh interpreter, separate from JAX CUDA.

The private inherited socket carries CPU numpy values only. Never fork a CUDA
runtime or send device tensors between the two frameworks.
"""
import atexit
import os
from multiprocessing.connection import Connection
import socket
import subprocess
import sys
import traceback


class FMPProcess:
    def __init__(self, checkpoint, seed, replan_each_step, device="cuda:0"):
        parent, child = socket.socketpair()
        self.process = None
        self.connection = Connection(parent.detach())
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-u", "-m", __name__, str(child.fileno()),
                 checkpoint, str(seed), str(int(replan_each_step)), device],
                pass_fds=(child.fileno(),),
            )
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()
        atexit.register(self.close)
        try:
            self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        if not self.connection.poll(600):
            self.close()
            raise RuntimeError("FMP worker did not reply within 600 seconds")
        try:
            ok, result = self.connection.recv()
        except EOFError as exc:
            raise RuntimeError("FMP worker exited unexpectedly; inspect its traceback in train.log") from exc
        if not ok:
            raise RuntimeError("FMP worker failed:\n" + result)
        return result

    def request(self, operation, policy, observation=None, log_prob=False):
        self.connection.send((operation, policy, observation, log_prob))
        return self._receive()

    def policy(self, index):
        return ProcessPolicy(self, index)

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None


class ProcessPolicy:
    def __init__(self, worker, index):
        self.worker, self.index = worker, index

    def start_episode(self):
        return self.worker.request("reset", self.index)

    def __call__(self, ob, log_prob=False):
        return self.worker.request("action", self.index, ob, log_prob)


def worker_main():
    fd, checkpoint, seed, replan, device = sys.argv[1:]
    connection = Connection(int(fd))
    last_request = None
    queries = 0
    try:
        import numpy as np
        import torch
        from robomimic.utils.file_utils import policy_from_checkpoint
        from backend.common.robomimic_policy import FlowMatchingBCPolicy, propose_chunk

        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        policies = [FlowMatchingBCPolicy(
            policy_from_checkpoint(ckpt_path=checkpoint, device=torch.device(device))[0],
            replan_each_step=bool(int(replan)),
        ) for _ in range(2)]
        if "jax" in sys.modules:
            raise RuntimeError("FMP worker unexpectedly imported JAX")
        print(f"FMP worker pid={os.getpid()}, seed={seed}, device={device}, JAX absent", flush=True)
        connection.send((True, None))
        evaluation_rng = None
        while True:
            try:
                operation, index, observation, log_prob = connection.recv()
            except EOFError:
                break
            if operation == "reset":
                result = policies[index].start_episode()
            elif operation == "chunk_config":
                config = policies[index].policy.policy.algo_config.horizon
                result = (config.observation_horizon, config.action_horizon)
            elif operation == "chunk":
                queries += 1
                last_request = (operation, index, observation, log_prob)
                result = propose_chunk(policies[index].policy, observation, int(log_prob))
            elif operation == "begin_eval":
                devices = [torch.device(device)] if torch.device(device).type == "cuda" else []
                evaluation_rng = torch.random.fork_rng(devices=devices)
                evaluation_rng.__enter__()
                torch.manual_seed(observation)
                result = None
            elif operation == "end_eval":
                evaluation_rng.__exit__(None, None, None)
                evaluation_rng = None
                result = None
            elif operation == "action":
                queries += 1
                last_request = (operation, index, observation, log_prob)
                result = policies[index](ob=observation, log_prob=log_prob)
            else:
                raise ValueError(f"Unknown FMP operation {operation}")
            connection.send((True, result))
    except BaseException:
        detail = traceback.format_exc()
        print(f"FMP failed at query {queries}, seed {seed}", file=sys.stderr, flush=True)
        print(detail, file=sys.stderr, flush=True)
        failure_dir = os.environ.get("FMP_FAILURE_DIR")
        if failure_dir:
            try:
                import pickle
                from pathlib import Path
                with (Path(failure_dir) / "fmp-failure.pkl").open("wb") as stream:
                    pickle.dump(dict(seed=seed, checkpoint=checkpoint, query=queries,
                                     request=last_request, traceback=detail), stream)
            except Exception:
                traceback.print_exc()
        try:
            connection.send((False, detail))
        except (BrokenPipeError, OSError):
            pass
        raise
    finally:
        connection.close()


if __name__ == "__main__":
    worker_main()
