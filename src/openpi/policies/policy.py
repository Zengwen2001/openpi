from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, Protocol, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

def _tree_map_python(fn, obj):
    """Tree map over dict leaves without using JAX. Used for PyTorch-only path."""
    if isinstance(obj, dict):
        return {k: _tree_map_python(fn, v) for k, v in obj.items()}
    return fn(obj)


def _copy_leaf(x):
    """Copy a leaf for input so transforms don't modify the original obs."""
    if isinstance(x, np.ndarray):
        return x.copy()
    if isinstance(x, list):
        return [np.asarray(v).copy() if isinstance(v, (np.ndarray, list)) else v for v in x]
    return x

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel | None,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
        triton_runner: "TritonRunner | None" = None,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling. Can be None when triton_runner is provided.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        self._triton_runner = triton_runner

        if self._triton_runner is not None:
            if self._model is None:
                # Triton path does not need a native model object.
                self._sample_actions = None
            elif self._is_pytorch_model:
                self._model = self._model.to(pytorch_device)
                self._model.eval()
                self._sample_actions = model.sample_actions
            else:
                self._sample_actions = nnx_utils.module_jit(model.sample_actions)
                self._rng = rng or jax.random.key(0)
        elif self._is_pytorch_model:
            if self._model is None:
                raise ValueError("model must be provided for native PyTorch policy inference.")
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            if self._model is None:
                raise ValueError("model must be provided for native JAX policy inference.")
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        # inputs = _tree_map_python(_copy_leaf, obs)
        inputs = self._input_transform(inputs)
        if self._triton_runner is not None:
            start_time = time.monotonic()
            with torch.cuda.nvtx.range("policy.infer.triton"):
                actions = self._triton_runner.sample_actions(inputs, noise=noise, **self._sample_kwargs)
            model_time = time.monotonic() - start_time
            outputs = {
                "state": np.asarray(inputs["state"]),
                "actions": np.asarray(actions),
            }
            outputs = self._output_transform(outputs)
            outputs["policy_timing"] = {
                "infer_ms": model_time * 1000,
            }
            return outputs

        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            # inputs = _tree_map_python(
            #     lambda x: torch.from_numpy(np.asarray(x)).to(self._pytorch_device)[None, ...],
            #     inputs,
            # )
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        with torch.cuda.nvtx.range("policy.infer.native"):
            outputs = {
                "state": inputs["state"],
                "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
            }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
            # outputs = _tree_map_python(
            #     lambda x: np.asarray(x[0, ...].detach().cpu()),
            #     outputs,
            # )
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results


class TritonRunner(Protocol):
    def sample_actions(self, inputs: dict, *, noise: np.ndarray | None = None, **kwargs) -> np.ndarray: ...
