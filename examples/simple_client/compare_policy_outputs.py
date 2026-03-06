import copy
import dataclasses
import enum
import logging
import math
from typing import Any

import numpy as np
from openpi_client import websocket_client_policy as _websocket_client_policy
import tyro

"""
python examples/simple_client/compare_policy_outputs.py   --env LIBERO   --native.host 0.0.0.0   --native.port 8000   --triton.host 0.0.0.0   --triton.port 8010   --num_steps 200   --seed 0   --atol 1e-3   --rtol 1e-3   --noise_horizon 10   --noise_dim 32
"""

class EnvMode(enum.Enum):
    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Endpoint:
    host: str = "0.0.0.0"
    port: int = 8000
    api_key: str | None = None


@dataclasses.dataclass
class Args:
    # Native server endpoint.
    native: Endpoint = dataclasses.field(default_factory=lambda: Endpoint(port=8000))
    # Triton server endpoint.
    triton: Endpoint = dataclasses.field(default_factory=lambda: Endpoint(port=8010))
    # Which observation schema to use.
    env: EnvMode = EnvMode.LIBERO
    # Number of compared inference steps (excluding warmup).
    num_steps: int = 200
    # Warmup steps sent to both backends before comparison.
    warmup_steps: int = 2
    # RNG seed for deterministic observation generation.
    seed: int = 0
    # Absolute tolerance for np.allclose.
    atol: float = 1e-3
    # Relative tolerance for np.allclose.
    rtol: float = 1e-3
    # Noise shape fed to policy sampling.
    noise_horizon: int = 10
    noise_dim: int = 32
    # Use the same per-step diffusion noise for both backends.
    use_fixed_noise: bool = True
    # Stop immediately when first mismatch appears.
    fail_fast: bool = False
    # Also compare returned "state" if present.
    compare_state: bool = False


def _random_observation_aloha(rng: np.random.Generator) -> dict[str, Any]:
    return {
        "state": np.ones((14,), dtype=np.float32),
        "images": {
            "cam_high": rng.integers(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_low": rng.integers(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_left_wrist": rng.integers(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_right_wrist": rng.integers(256, size=(3, 224, 224), dtype=np.uint8),
        },
        "prompt": "do something",
    }


def _random_observation_droid(rng: np.random.Generator) -> dict[str, Any]:
    return {
        "observation/exterior_image_1_left": rng.integers(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image_left": rng.integers(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/joint_position": rng.random(7, dtype=np.float32),
        "observation/gripper_position": rng.random(1, dtype=np.float32),
        "prompt": "do something",
    }


def _random_observation_libero(rng: np.random.Generator) -> dict[str, Any]:
    return {
        "observation/state": rng.random(8, dtype=np.float32),
        "observation/image": rng.integers(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }


def _get_obs_fn(env: EnvMode):
    return {
        EnvMode.ALOHA: _random_observation_aloha,
        EnvMode.ALOHA_SIM: _random_observation_aloha,
        EnvMode.DROID: _random_observation_droid,
        EnvMode.LIBERO: _random_observation_libero,
    }[env]


def _compare_array(
    name: str,
    a: np.ndarray,
    b: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> tuple[bool, dict[str, float]]:
    if a.shape != b.shape:
        return False, {"shape_mismatch": 1.0}

    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff**2))
    metrics = {
        "mean_abs": float(np.mean(abs_diff)),
        "max_abs": float(np.max(abs_diff)),
        "rmse": math.sqrt(mse),
    }
    ok = bool(np.allclose(a, b, atol=atol, rtol=rtol))
    if not ok:
        logging.debug("[%s] mismatch metrics: %s", name, metrics)
    return ok, metrics


def main(args: Args) -> None:
    logging.info("Connecting native server: ws://%s:%d", args.native.host, args.native.port)
    native_policy = _websocket_client_policy.WebsocketClientPolicy(
        host=args.native.host,
        port=args.native.port,
        api_key=args.native.api_key,
    )
    logging.info("Connecting triton server: ws://%s:%d", args.triton.host, args.triton.port)
    triton_policy = _websocket_client_policy.WebsocketClientPolicy(
        host=args.triton.host,
        port=args.triton.port,
        api_key=args.triton.api_key,
    )

    logging.info("Native metadata: %s", native_policy.get_server_metadata())
    logging.info("Triton metadata: %s", triton_policy.get_server_metadata())

    obs_fn = _get_obs_fn(args.env)
    rng = np.random.default_rng(args.seed)

    for _ in range(args.warmup_steps):
        obs = obs_fn(rng)
        noise = None
        if args.use_fixed_noise:
            noise = rng.standard_normal((args.noise_horizon, args.noise_dim)).astype(np.float32)
        native_policy.infer(copy.deepcopy(obs), noise=noise)
        triton_policy.infer(copy.deepcopy(obs), noise=noise)

    action_step_metrics: list[dict[str, float]] = []
    state_step_metrics: list[dict[str, float]] = []
    mismatch_steps: list[int] = []
    state_mismatch_steps: list[int] = []

    for step in range(args.num_steps):
        obs = obs_fn(rng)
        noise = None
        if args.use_fixed_noise:
            noise = rng.standard_normal((args.noise_horizon, args.noise_dim)).astype(np.float32)
        native_out = native_policy.infer(copy.deepcopy(obs), noise=noise)
        triton_out = triton_policy.infer(copy.deepcopy(obs), noise=noise)

        native_actions = np.asarray(native_out["actions"])
        triton_actions = np.asarray(triton_out["actions"])
        action_ok, action_metrics = _compare_array(
            "actions",
            native_actions,
            triton_actions,
            atol=args.atol,
            rtol=args.rtol,
        )
        action_step_metrics.append(action_metrics)
        if not action_ok:
            mismatch_steps.append(step)

        if args.compare_state and "state" in native_out and "state" in triton_out:
            state_ok, state_metrics = _compare_array(
                "state",
                np.asarray(native_out["state"]),
                np.asarray(triton_out["state"]),
                atol=args.atol,
                rtol=args.rtol,
            )
            state_step_metrics.append(state_metrics)
            if not state_ok:
                state_mismatch_steps.append(step)

        if args.fail_fast and (not action_ok or (args.compare_state and step in state_mismatch_steps)):
            break

    def _agg(step_metrics: list[dict[str, float]], key: str) -> float:
        if not step_metrics:
            return float("nan")
        return float(np.mean([m[key] for m in step_metrics if key in m]))

    print("=== Alignment Report (native vs triton) ===")
    print(f"env={args.env.value} steps={len(action_step_metrics)} seed={args.seed}")
    print(f"tolerance: atol={args.atol} rtol={args.rtol}")
    print(f"fixed_noise={args.use_fixed_noise} noise_shape=({args.noise_horizon}, {args.noise_dim})")
    print(
        "actions: "
        f"mean_abs={_agg(action_step_metrics, 'mean_abs'):.6f}, "
        f"max_abs={_agg(action_step_metrics, 'max_abs'):.6f}, "
        f"rmse={_agg(action_step_metrics, 'rmse'):.6f}, "
        f"mismatch_steps={len(mismatch_steps)}"
    )
    if mismatch_steps:
        print(f"action mismatch step examples: {mismatch_steps[:10]}")

    if args.compare_state:
        print(
            "state: "
            f"mean_abs={_agg(state_step_metrics, 'mean_abs'):.6f}, "
            f"max_abs={_agg(state_step_metrics, 'max_abs'):.6f}, "
            f"rmse={_agg(state_step_metrics, 'rmse'):.6f}, "
            f"mismatch_steps={len(state_mismatch_steps)}"
        )
        if state_mismatch_steps:
            print(f"state mismatch step examples: {state_mismatch_steps[:10]}")

    passed = len(mismatch_steps) == 0 and (not args.compare_state or len(state_mismatch_steps) == 0)
    if passed:
        print("RESULT: PASS")
    else:
        print("RESULT: FAIL")
        raise SystemExit(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(tyro.cli(Args))
