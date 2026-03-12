import dataclasses
import enum
import logging
import socket
from typing import Literal

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.policies import triton_runner as _triton_runner
from openpi.serving import websocket_policy_server
from openpi.training import config as _config

"""
python /mnt/public/zengwen/openpi/scripts/serve_policy.py \
  policy:checkpoint \
  --policy.config pi05_libero \
  --policy.dir /mnt/public/zengwen/openpi/pi_models/pi05_libero

python /mnt/public/zengwen/openpi/scripts/serve_policy.py \
  --backend triton \
  --triton.checkpoint /mnt/public/zengwen/openpi/realtime-vla/converted_checkpoint.pkl \
  policy:checkpoint \
  --policy.config pi05_libero \
  --policy.dir /mnt/public/zengwen/openpi/pi_models/pi05_libero
"""

class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Triton:
    """Arguments for Triton Pi05 backend."""

    # Path to realtime-vla pi05 inference module (pi05_infer.py).
    module_path: str = "/mnt/public/zengwen/openpi/realtime-vla/pi05_infer.py"
    # Path to converted checkpoint.pkl used by realtime-vla Pi05Inference.
    checkpoint: str | None = None
    device: str = "cuda"
    num_views: int = 3
    action_horizon: int = 10
    action_dim: int = 32
    tokenizer_path: str | None = None
    max_tokenize_len: int = 200
    discrete_state_input: bool = True


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # Inference backend. `native` uses OpenPI model runtime; `triton` uses realtime-vla Pi05Inference.
    backend: Literal["native", "triton"] = "native"

    # Triton backend settings.
    triton: Triton = dataclasses.field(default_factory=Triton)

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def create_triton_policy(checkpoint: Checkpoint, args: Args) -> _policy.Policy:
    if args.triton.checkpoint is None:
        raise ValueError("Triton backend requires --triton.checkpoint.")

    train_config = _config.get_config(checkpoint.config)
    triton_runner = _triton_runner.TritonPi05Runner(
        module_path=args.triton.module_path,
        checkpoint_path=args.triton.checkpoint,
        device=args.triton.device,
        num_views=args.triton.num_views,
        action_horizon=args.triton.action_horizon,
        action_dim=args.triton.action_dim,
        tokenizer_path=args.triton.tokenizer_path,
        max_tokenize_len=args.triton.max_tokenize_len,
        discrete_state_input=args.triton.discrete_state_input,
    )
    return _policy_config.create_triton_policy(
        train_config,
        checkpoint.dir,
        triton_runner=triton_runner,
        default_prompt=args.default_prompt,
    )


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            if args.backend == "triton":
                return create_triton_policy(args.policy, args)
            return _policy_config.create_trained_policy(
                _config.get_config(args.policy.config), args.policy.dir, default_prompt=args.default_prompt
            )
        case Default():
            if checkpoint := DEFAULT_CHECKPOINT.get(args.env):
                if args.backend == "triton":
                    return create_triton_policy(checkpoint, args)
                return create_default_policy(args.env, default_prompt=args.default_prompt)
            raise ValueError(f"Unsupported environment mode: {args.env}")


def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
