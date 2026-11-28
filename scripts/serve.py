"""Serve a local OpenPI PyTorch checkpoint for LIBERO on the loopback interface."""
import argparse
import dataclasses
from pathlib import Path

import torch
from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config


class InferencePolicy:
    def __init__(self, policy):
        self.policy = policy

    @torch.inference_mode()
    def infer(self, observation):
        return self.policy.infer(observation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    ckpt = args.checkpoint.resolve()
    for file in ("model.safetensors", "assets/physical-intelligence/libero/norm_stats.json"):
        if not (ckpt / file).is_file():
            parser.error(f"Missing checkpoint file {file}")
    torch.manual_seed(args.seed)
    cfg = config.get_config("pi0_libero")
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    policy = policy_config.create_trained_policy(cfg, ckpt, pytorch_device="cuda:0")
    WebsocketPolicyServer(InferencePolicy(policy), host="127.0.0.1", port=args.port).serve_forever()


if __name__ == "__main__":
    main()
