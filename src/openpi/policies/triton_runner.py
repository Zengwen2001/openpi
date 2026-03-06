from __future__ import annotations

import importlib.util
import pathlib
import pickle
import sys
from typing import Any

import numpy as np
import torch

from openpi import transforms as _transforms
from openpi.models import model as _model


class TritonPi05Runner:
    """Adapter to run realtime-vla Pi05 Triton inference from OpenPI policy inputs."""

    def __init__(
        self,
        *,
        module_path: str | pathlib.Path,
        checkpoint_path: str | pathlib.Path,
        device: str = "cuda",
        num_views: int = 3,
        action_horizon: int = 10,
        action_dim: int = 32,
        tokenizer_path: str | None = None,
        max_tokenize_len: int = 200,
        discrete_state_input: bool = True,
    ) -> None:
        if not discrete_state_input:
            raise ValueError("Triton Pi05 runner requires discrete_state_input=True when using input_ids.")
        if num_views < 1 or num_views > len(_model.IMAGE_KEYS):
            raise ValueError(f"num_views must be in [1, {len(_model.IMAGE_KEYS)}], got: {num_views}")

        self._device = torch.device(device)
        self._action_horizon = action_horizon
        self._action_dim = action_dim
        self._view_keys = tuple(_model.IMAGE_KEYS[:num_views])
        self._trace_index = 0

        checkpoint = self._load_checkpoint(checkpoint_path)
        module = self._load_module(module_path)
        self._infer = module.Pi05Inference(
            checkpoint=checkpoint,
            num_views=num_views,
            chunk_size=action_horizon,
            tokenizer_path=tokenizer_path,
            max_tokenize_len=max_tokenize_len,
            discrete_state_input=discrete_state_input,
        )

    def sample_actions(self, inputs: dict, *, noise: np.ndarray | None = None, **kwargs: Any) -> np.ndarray:
        # Triton backend currently runs fixed 10-step diffusion captured in CUDAGraph.
        kwargs.pop("num_steps", None)

        image_dict = inputs["image"]
        missing = [k for k in self._view_keys if k not in image_dict]
        if missing:
            raise ValueError(f"Missing image keys for Triton runner: {missing}")

        images = np.stack([self._to_normalized_image(image_dict[key]) for key in self._view_keys], axis=0)
        images_t = torch.from_numpy(images).to(device=self._device, dtype=torch.float32, non_blocking=True)

        if noise is None:
            noise_t = torch.randn((self._action_horizon, self._action_dim), device=self._device, dtype=torch.float32)
        else:
            noise_arr = np.asarray(noise, dtype=np.float32)
            if noise_arr.ndim == 3:
                if noise_arr.shape[0] != 1:
                    raise ValueError(f"Expected noise batch size 1, got shape: {noise_arr.shape}")
                noise_arr = noise_arr[0]
            if noise_arr.ndim != 2:
                raise ValueError(f"Expected noise shape (horizon, dim), got: {noise_arr.shape}")
            if noise_arr.shape[0] != self._action_horizon:
                raise ValueError(
                    f"Noise horizon mismatch: expected {self._action_horizon}, got {noise_arr.shape[0]}"
                )
            if noise_arr.shape[1] < self._action_dim:
                noise_arr = _transforms.pad_to_dim(noise_arr, self._action_dim, axis=-1, value=0.0)
            elif noise_arr.shape[1] > self._action_dim:
                noise_arr = noise_arr[:, : self._action_dim]
            noise_t = torch.from_numpy(noise_arr).to(device=self._device, dtype=torch.float32, non_blocking=True)

        input_ids = self._build_input_ids(
            inputs["tokenized_prompt"],
            inputs["tokenized_prompt_mask"],
        )

        with torch.inference_mode():
            with torch.cuda.nvtx.range("triton_runner.sample_actions"):
                actions = self._infer.forward(
                    observation_images_normalized=images_t,
                    diffusion_noise=noise_t,
                    input_ids=input_ids,
                )
        return actions.detach().cpu().float().numpy()

    def _build_input_ids(self, tokenized_prompt: np.ndarray, tokenized_prompt_mask: np.ndarray) -> torch.Tensor:
        tokens = np.asarray(tokenized_prompt)
        mask = np.asarray(tokenized_prompt_mask, dtype=bool)

        if tokens.ndim == 2:
            if tokens.shape[0] != 1:
                raise ValueError(f"Expected tokenized prompt batch size 1, got shape: {tokens.shape}")
            tokens = tokens[0]
            mask = mask[0]
        if tokens.ndim != 1:
            raise ValueError(f"Expected tokenized prompt shape (L,), got: {tokens.shape}")
        if tokens.shape != mask.shape:
            raise ValueError(f"Token and mask shape mismatch: {tokens.shape=} {mask.shape=}")

        input_ids = tokens[mask]
        if input_ids.size == 0:
            raise ValueError("No valid input_ids after applying tokenized_prompt_mask.")
        return torch.from_numpy(input_ids.astype(np.int64, copy=False)).to(self._device, non_blocking=True)

    def _to_normalized_image(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image)
        if image.ndim != 3:
            raise ValueError(f"Expected 3D image tensor, got shape: {image.shape}")
        if image.shape[0] == 3 and image.shape[-1] != 3:
            image = np.transpose(image, (1, 2, 0))

        if np.issubdtype(image.dtype, np.floating):
            image = image.astype(np.float32, copy=False)
            min_val = float(np.min(image))
            max_val = float(np.max(image))
            if min_val >= -1.0 and max_val <= 1.0:
                # Already normalized to [-1, 1], or [0, 1].
                if min_val >= 0.0:
                    image = image * 2.0 - 1.0
            else:
                # Assume [0, 255]-style inputs.
                image = image / 255.0 * 2.0 - 1.0
            return image

        image = image.astype(np.float32, copy=False)
        return image / 255.0 * 2.0 - 1.0

    def _load_checkpoint(self, checkpoint_path: str | pathlib.Path) -> dict[str, Any]:
        path = pathlib.Path(checkpoint_path).expanduser().resolve()
        with path.open("rb") as f:
            checkpoint = pickle.load(f)
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Triton checkpoint must be a dict, got: {type(checkpoint)}")
        return checkpoint

    def _load_module(self, module_path: str | pathlib.Path):
        path = pathlib.Path(module_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Triton module not found: {path}")

        module_dir = str(path.parent)
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)

        module_name = f"_openpi_triton_pi05_{abs(hash(str(path)))}"
        module = sys.modules.get(module_name)
        if module is not None:
            return module

        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load Triton module spec from: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
