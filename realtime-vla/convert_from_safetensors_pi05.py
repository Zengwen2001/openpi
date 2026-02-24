import argparse
import math
import pickle
import re
from typing import Iterable

import torch
from safetensors import safe_open
from transformers import AutoTokenizer


def _find_unique_key(keys: list[str], *, suffix: str, contains: Iterable[str]) -> str:
    contains = list(contains)
    matches = [k for k in keys if k.endswith(suffix) and all(s in k for s in contains)]
    if not matches:
        raise KeyError(f"No key found for suffix={suffix!r}, contains={contains!r}")
    if len(matches) > 1:
        raise KeyError(f"Multiple keys found for suffix={suffix!r}, contains={contains!r}: {matches[:5]}")
    return matches[0]


def _collect_layer_ids(keys: list[str], pattern: str) -> list[int]:
    prog = re.compile(pattern)
    ids = sorted({int(m.group(1)) for k in keys if (m := prog.search(k))})
    if not ids:
        raise ValueError(f"No layer ids matched regex: {pattern}")
    return ids


def _to_kernel(linear_weight: torch.Tensor) -> torch.Tensor:
    # PyTorch Linear weight is [out, in], Triton kernels expect [in, out].
    return linear_weight.transpose(0, 1).contiguous()


def _to_bf16_cpu(x: torch.Tensor) -> torch.Tensor:
    return x.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()


def _rope_interleave_q(weight_q: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    # Convert [..., 2*half] layout to interleaved [..., half, 2] layout expected by realtime-vla kernels.
    in_dim = weight_q.shape[0]
    return (
        weight_q.view(in_dim, num_heads, 2, head_dim // 2)
        .transpose(2, 3)
        .reshape(in_dim, num_heads * head_dim)
        .contiguous()
    )


def _rope_interleave_k(weight_k: torch.Tensor, head_dim: int) -> torch.Tensor:
    in_dim = weight_k.shape[0]
    return weight_k.view(in_dim, 2, head_dim // 2).transpose(1, 2).reshape(in_dim, head_dim).contiguous()


def _prepare_decoder_time_embeds(num_steps: int = 10) -> torch.Tensor:
    dt = -1.0 / num_steps
    t = 1.0
    min_period = 4e-3
    max_period = 4.0
    embedding_dim = 1024
    fraction = torch.linspace(0.0, 1.0, embedding_dim // 2, dtype=torch.float32)
    period = min_period * (max_period / min_period) ** fraction
    inv_period = 1.0 / period
    out = []
    for _ in range(num_steps):
        x = (t * inv_period) * (2 * math.pi)
        out.append(torch.cat([torch.sin(x), torch.cos(x)], dim=0))
        t += dt
    return torch.stack(out, dim=0).to(torch.bfloat16).cpu()


def _build_language_embeds(
    embedding_weight: torch.Tensor,
    *,
    prompt: str | None,
    tokenizer_path: str | None,
) -> torch.Tensor:
    if tokenizer_path is None:
        return torch.zeros((1, embedding_weight.shape[1]), dtype=torch.bfloat16, device="cpu")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    text = (prompt or "do something").strip().replace("_", " ") + "\n"
    token_ids = tokenizer([text], max_length=48, return_tensors="pt")["input_ids"][0]
    emb = torch.nn.functional.embedding(token_ids, embedding_weight.to(torch.float32))
    emb = emb * math.sqrt(embedding_weight.shape[1])
    return emb.to(torch.bfloat16).cpu()


def convert(safetensors_path: str, output_path: str, *, prompt: str | None, tokenizer_path: str | None) -> None:
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        metadata = f.metadata() or {}

        def get(*, suffix: str, contains: Iterable[str]) -> torch.Tensor:
            return f.get_tensor(_find_unique_key(keys, suffix=suffix, contains=contains))

        vision_layer_ids = _collect_layer_ids(
            keys,
            r"vision_model\.encoder\.layers\.(\d+)\.self_attn\.q_proj\.weight$",
        )
        encoder_layer_ids = _collect_layer_ids(
            keys,
            r"paligemma.*language_model\.(?:model\.)?layers\.(\d+)\.self_attn\.q_proj\.weight$",
        )
        decoder_layer_ids = _collect_layer_ids(
            keys,
            r"gemma_expert\.model\.layers\.(\d+)\.self_attn\.q_proj\.weight$",
        )

        if len(vision_layer_ids) != 27:
            raise ValueError(f"Expected 27 vision layers, got {len(vision_layer_ids)}: {vision_layer_ids}")
        if len(encoder_layer_ids) != 18:
            raise ValueError(f"Expected 18 encoder layers, got {len(encoder_layer_ids)}: {encoder_layer_ids}")
        if len(decoder_layer_ids) != 18:
            raise ValueError(f"Expected 18 decoder layers, got {len(decoder_layer_ids)}: {decoder_layer_ids}")

        root_contains = ("paligemma_with_expert",)

        # Vision stem + final norm
        vision_patch_w = get(
            suffix="vision_model.embeddings.patch_embedding.weight",
            contains=(*root_contains, "vision_tower"),
        ).permute(2, 3, 1, 0)
        vision_patch_b = get(
            suffix="vision_model.embeddings.patch_embedding.bias",
            contains=(*root_contains, "vision_tower"),
        )
        vision_pos = get(
            suffix="vision_model.embeddings.position_embedding.weight",
            contains=(*root_contains, "vision_tower"),
        )
        vision_final_norm_w = get(
            suffix="vision_model.post_layernorm.weight",
            contains=(*root_contains, "vision_tower"),
        )
        vision_final_norm_b = get(
            suffix="vision_model.post_layernorm.bias",
            contains=(*root_contains, "vision_tower"),
        )

        # Vision layers
        vision_attn_qkv_w = []
        vision_attn_qkv_b = []
        vision_attn_o_w = []
        vision_attn_o_b = []
        vision_ffn_up_w = []
        vision_ffn_up_b = []
        vision_ffn_down_w = []
        vision_ffn_down_b = []
        vision_pre_attn_norm_w = []
        vision_pre_attn_norm_b = []
        vision_pre_ffn_norm_w = []
        vision_pre_ffn_norm_b = []
        for i in vision_layer_ids:
            suffix = f"vision_model.encoder.layers.{i}"
            q_w = _to_kernel(get(suffix=f"{suffix}.self_attn.q_proj.weight", contains=(*root_contains, "vision_tower")))
            k_w = _to_kernel(get(suffix=f"{suffix}.self_attn.k_proj.weight", contains=(*root_contains, "vision_tower")))
            v_w = _to_kernel(get(suffix=f"{suffix}.self_attn.v_proj.weight", contains=(*root_contains, "vision_tower")))
            q_b = get(suffix=f"{suffix}.self_attn.q_proj.bias", contains=(*root_contains, "vision_tower"))
            k_b = get(suffix=f"{suffix}.self_attn.k_proj.bias", contains=(*root_contains, "vision_tower"))
            v_b = get(suffix=f"{suffix}.self_attn.v_proj.bias", contains=(*root_contains, "vision_tower"))
            vision_attn_qkv_w.append(torch.cat([q_w, k_w, v_w], dim=1))
            vision_attn_qkv_b.append(torch.cat([q_b, k_b, v_b], dim=0))
            vision_attn_o_w.append(
                _to_kernel(get(suffix=f"{suffix}.self_attn.out_proj.weight", contains=(*root_contains, "vision_tower")))
            )
            vision_attn_o_b.append(
                get(suffix=f"{suffix}.self_attn.out_proj.bias", contains=(*root_contains, "vision_tower"))
            )
            vision_ffn_up_w.append(
                _to_kernel(get(suffix=f"{suffix}.mlp.fc1.weight", contains=(*root_contains, "vision_tower")))
            )
            vision_ffn_up_b.append(get(suffix=f"{suffix}.mlp.fc1.bias", contains=(*root_contains, "vision_tower")))
            vision_ffn_down_w.append(
                _to_kernel(get(suffix=f"{suffix}.mlp.fc2.weight", contains=(*root_contains, "vision_tower")))
            )
            vision_ffn_down_b.append(get(suffix=f"{suffix}.mlp.fc2.bias", contains=(*root_contains, "vision_tower")))
            vision_pre_attn_norm_w.append(
                get(suffix=f"{suffix}.layer_norm1.weight", contains=(*root_contains, "vision_tower"))
            )
            vision_pre_attn_norm_b.append(
                get(suffix=f"{suffix}.layer_norm1.bias", contains=(*root_contains, "vision_tower"))
            )
            vision_pre_ffn_norm_w.append(
                get(suffix=f"{suffix}.layer_norm2.weight", contains=(*root_contains, "vision_tower"))
            )
            vision_pre_ffn_norm_b.append(
                get(suffix=f"{suffix}.layer_norm2.bias", contains=(*root_contains, "vision_tower"))
            )

        # Encoder stem
        encoder_mm_w = _to_kernel(
            get(suffix="multi_modal_projector.linear.weight", contains=(*root_contains, "paligemma"))
        )
        encoder_mm_b = get(suffix="multi_modal_projector.linear.bias", contains=(*root_contains, "paligemma"))

        # Encoder layers (PaliGemma language model)
        encoder_attn_qkv_w = []
        encoder_attn_o_w = []
        encoder_ffn_gate_w = []
        encoder_ffn_up_w = []
        encoder_ffn_down_w = []
        for i in encoder_layer_ids:
            suffix = f"layers.{i}"
            contains = (*root_contains, "paligemma", "language_model")
            pre_attn_scale = 1.0 + get(suffix=f"{suffix}.input_layernorm.weight", contains=contains).to(torch.float32)
            pre_ffn_scale = 1.0 + get(suffix=f"{suffix}.post_attention_layernorm.weight", contains=contains).to(
                torch.float32
            )

            q_w = _to_kernel(get(suffix=f"{suffix}.self_attn.q_proj.weight", contains=contains)).to(torch.float32)
            k_w = _to_kernel(get(suffix=f"{suffix}.self_attn.k_proj.weight", contains=contains)).to(torch.float32)
            v_w = _to_kernel(get(suffix=f"{suffix}.self_attn.v_proj.weight", contains=contains)).to(torch.float32)
            q_w = q_w * pre_attn_scale[:, None]
            k_w = k_w * pre_attn_scale[:, None]
            v_w = v_w * pre_attn_scale[:, None]
            q_w = _rope_interleave_q(q_w, num_heads=8, head_dim=256)
            k_w = _rope_interleave_k(k_w, head_dim=256)

            encoder_attn_qkv_w.append(torch.cat([q_w, k_w, v_w], dim=1))
            encoder_attn_o_w.append(
                _to_kernel(get(suffix=f"{suffix}.self_attn.o_proj.weight", contains=contains)).to(torch.float32)
            )

            gate_w = _to_kernel(get(suffix=f"{suffix}.mlp.gate_proj.weight", contains=contains)).to(torch.float32)
            up_w = _to_kernel(get(suffix=f"{suffix}.mlp.up_proj.weight", contains=contains)).to(torch.float32)
            down_w = _to_kernel(get(suffix=f"{suffix}.mlp.down_proj.weight", contains=contains)).to(torch.float32)
            encoder_ffn_gate_w.append(gate_w * pre_ffn_scale[:, None])
            encoder_ffn_up_w.append(up_w * pre_ffn_scale[:, None])
            encoder_ffn_down_w.append(down_w)

        # Decoder layers (Gemma expert)
        decoder_attn_qkv_w = []
        decoder_attn_o_w = []
        decoder_ffn_gate_w = []
        decoder_ffn_up_w = []
        decoder_ffn_down_w = []
        decoder_pre_attn_norm_mod_w = []
        decoder_pre_attn_norm_mod_b = []
        decoder_pre_ffn_norm_mod_w = []
        decoder_pre_ffn_norm_mod_b = []
        for i in decoder_layer_ids:
            suffix = f"layers.{i}"
            contains = (*root_contains, "gemma_expert", "model")
            q_w = _to_kernel(get(suffix=f"{suffix}.self_attn.q_proj.weight", contains=contains)).to(torch.float32)
            k_w = _to_kernel(get(suffix=f"{suffix}.self_attn.k_proj.weight", contains=contains)).to(torch.float32)
            v_w = _to_kernel(get(suffix=f"{suffix}.self_attn.v_proj.weight", contains=contains)).to(torch.float32)
            q_w = _rope_interleave_q(q_w, num_heads=8, head_dim=256)
            k_w = _rope_interleave_k(k_w, head_dim=256)

            decoder_attn_qkv_w.append(torch.cat([q_w, k_w, v_w], dim=1))
            decoder_attn_o_w.append(
                _to_kernel(get(suffix=f"{suffix}.self_attn.o_proj.weight", contains=contains)).to(torch.float32)
            )
            decoder_ffn_gate_w.append(
                _to_kernel(get(suffix=f"{suffix}.mlp.gate_proj.weight", contains=contains)).to(torch.float32)
            )
            decoder_ffn_up_w.append(
                _to_kernel(get(suffix=f"{suffix}.mlp.up_proj.weight", contains=contains)).to(torch.float32)
            )
            decoder_ffn_down_w.append(
                _to_kernel(get(suffix=f"{suffix}.mlp.down_proj.weight", contains=contains)).to(torch.float32)
            )

            decoder_pre_attn_norm_mod_w.append(
                _to_kernel(get(suffix=f"{suffix}.input_layernorm.dense.weight", contains=contains)).to(torch.float32)
            )
            decoder_pre_attn_norm_mod_b.append(
                get(suffix=f"{suffix}.input_layernorm.dense.bias", contains=contains).to(torch.float32)
            )
            decoder_pre_ffn_norm_mod_w.append(
                _to_kernel(get(suffix=f"{suffix}.post_attention_layernorm.dense.weight", contains=contains)).to(
                    torch.float32
                )
            )
            decoder_pre_ffn_norm_mod_b.append(
                get(suffix=f"{suffix}.post_attention_layernorm.dense.bias", contains=contains).to(torch.float32)
            )

        decoder_final_norm_mod_w = _to_kernel(
            get(suffix="gemma_expert.model.norm.dense.weight", contains=root_contains)
        ).to(torch.float32)
        decoder_final_norm_mod_b = get(
            suffix="gemma_expert.model.norm.dense.bias", contains=root_contains
        ).to(torch.float32)

        # Top-level MLP/projections
        # Top-level PI0Pytorch heads are usually stored without the paligemma_with_expert prefix.
        decoder_time_mlp_in_w = _to_kernel(get(suffix="time_mlp_in.weight", contains=()))
        decoder_time_mlp_in_b = get(suffix="time_mlp_in.bias", contains=())
        decoder_time_mlp_out_w = _to_kernel(get(suffix="time_mlp_out.weight", contains=()))
        decoder_time_mlp_out_b = get(suffix="time_mlp_out.bias", contains=())
        decoder_action_in_proj_w = _to_kernel(get(suffix="action_in_proj.weight", contains=()))
        decoder_action_in_proj_b = get(suffix="action_in_proj.bias", contains=())
        decoder_action_out_proj_w = _to_kernel(get(suffix="action_out_proj.weight", contains=()))
        decoder_action_out_proj_b = get(suffix="action_out_proj.bias", contains=())

        try:
            embedding_weight = get(
                suffix="embed_tokens.weight",
                contains=(*root_contains, "paligemma", "language_model"),
            )
        except KeyError:
            # Some safetensors files store shared language embeddings only once and expose
            # the alias mapping in metadata (embed_tokens -> lm_head).
            alias_source = next(
                (k for k in metadata if k.endswith("language_model.embed_tokens.weight")),
                None,
            )
            alias_target = metadata.get(alias_source) if alias_source is not None else None
            if isinstance(alias_target, str) and alias_target in keys:
                embedding_weight = f.get_tensor(alias_target)
            else:
                embedding_weight = get(
                    suffix="lm_head.weight",
                    contains=(*root_contains, "paligemma"),
                )
        language_embeds = _build_language_embeds(embedding_weight, prompt=prompt, tokenizer_path=tokenizer_path)

    weights = {
        "embedding_weight": _to_bf16_cpu(embedding_weight),
        "vision_patch_embedding_w": _to_bf16_cpu(vision_patch_w),
        "vision_patch_embedding_b": _to_bf16_cpu(vision_patch_b),
        "vision_position_embedding": _to_bf16_cpu(vision_pos),
        "vision_attn_qkv_w": _to_bf16_cpu(torch.stack(vision_attn_qkv_w, dim=0)),
        "vision_attn_qkv_b": _to_bf16_cpu(torch.stack(vision_attn_qkv_b, dim=0)),
        "vision_attn_o_w": _to_bf16_cpu(torch.stack(vision_attn_o_w, dim=0)),
        "vision_attn_o_b": _to_bf16_cpu(torch.stack(vision_attn_o_b, dim=0)),
        "vision_ffn_up_w": _to_bf16_cpu(torch.stack(vision_ffn_up_w, dim=0)),
        "vision_ffn_up_b": _to_bf16_cpu(torch.stack(vision_ffn_up_b, dim=0)),
        "vision_ffn_down_w": _to_bf16_cpu(torch.stack(vision_ffn_down_w, dim=0)),
        "vision_ffn_down_b": _to_bf16_cpu(torch.stack(vision_ffn_down_b, dim=0)),
        "vision_pre_attn_norm_w": _to_bf16_cpu(torch.stack(vision_pre_attn_norm_w, dim=0)),
        "vision_pre_attn_norm_b": _to_bf16_cpu(torch.stack(vision_pre_attn_norm_b, dim=0)),
        "vision_pre_ffn_norm_w": _to_bf16_cpu(torch.stack(vision_pre_ffn_norm_w, dim=0)),
        "vision_pre_ffn_norm_b": _to_bf16_cpu(torch.stack(vision_pre_ffn_norm_b, dim=0)),
        "vision_final_norm_w": _to_bf16_cpu(vision_final_norm_w),
        "vision_final_norm_b": _to_bf16_cpu(vision_final_norm_b),
        "encoder_multi_modal_projector_w": _to_bf16_cpu(encoder_mm_w),
        "encoder_multi_modal_projector_b": _to_bf16_cpu(encoder_mm_b),
        "encoder_attn_qkv_w": _to_bf16_cpu(torch.stack(encoder_attn_qkv_w, dim=0)),
        "encoder_attn_o_w": _to_bf16_cpu(torch.stack(encoder_attn_o_w, dim=0)),
        "encoder_ffn_gate_w": _to_bf16_cpu(torch.stack(encoder_ffn_gate_w, dim=0)),
        "encoder_ffn_up_w": _to_bf16_cpu(torch.stack(encoder_ffn_up_w, dim=0)),
        "encoder_ffn_down_w": _to_bf16_cpu(torch.stack(encoder_ffn_down_w, dim=0)),
        "decoder_time_embeds": _prepare_decoder_time_embeds(num_steps=10),
        "decoder_time_mlp_in_w": _to_bf16_cpu(decoder_time_mlp_in_w),
        "decoder_time_mlp_in_b": _to_bf16_cpu(decoder_time_mlp_in_b),
        "decoder_time_mlp_out_w": _to_bf16_cpu(decoder_time_mlp_out_w),
        "decoder_time_mlp_out_b": _to_bf16_cpu(decoder_time_mlp_out_b),
        "decoder_action_in_proj_w": _to_bf16_cpu(decoder_action_in_proj_w),
        "decoder_action_in_proj_b": _to_bf16_cpu(decoder_action_in_proj_b),
        "decoder_pre_attn_norm_mod_w": _to_bf16_cpu(torch.stack(decoder_pre_attn_norm_mod_w, dim=0)),
        "decoder_pre_attn_norm_mod_b": _to_bf16_cpu(torch.stack(decoder_pre_attn_norm_mod_b, dim=0)),
        "decoder_pre_ffn_norm_mod_w": _to_bf16_cpu(torch.stack(decoder_pre_ffn_norm_mod_w, dim=0)),
        "decoder_pre_ffn_norm_mod_b": _to_bf16_cpu(torch.stack(decoder_pre_ffn_norm_mod_b, dim=0)),
        "decoder_attn_qkv_w": _to_bf16_cpu(torch.stack(decoder_attn_qkv_w, dim=0)),
        "decoder_attn_o_w": _to_bf16_cpu(torch.stack(decoder_attn_o_w, dim=0)),
        "decoder_ffn_gate_w": _to_bf16_cpu(torch.stack(decoder_ffn_gate_w, dim=0)),
        "decoder_ffn_up_w": _to_bf16_cpu(torch.stack(decoder_ffn_up_w, dim=0)),
        "decoder_ffn_down_w": _to_bf16_cpu(torch.stack(decoder_ffn_down_w, dim=0)),
        "decoder_action_out_proj_w": _to_bf16_cpu(decoder_action_out_proj_w),
        "decoder_action_out_proj_b": _to_bf16_cpu(decoder_action_out_proj_b),
        "decoder_final_norm_mod_w": _to_bf16_cpu(decoder_final_norm_mod_w),
        "decoder_final_norm_mod_b": _to_bf16_cpu(decoder_final_norm_mod_b),
        "language_embeds": _to_bf16_cpu(language_embeds),
    }

    with open(output_path, "wb") as f:
        pickle.dump(weights, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[ok] wrote converted checkpoint: {output_path}")
    print(f"[ok] language_embeds shape: {tuple(weights['language_embeds'].shape)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PI05 model.safetensors to realtime-vla converted_checkpoint.pkl")
    parser.add_argument("--safetensors_path", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="do something")
    parser.add_argument("--tokenizer_path", type=str, default=None)
    args = parser.parse_args()

    convert(
        safetensors_path=args.safetensors_path,
        output_path=args.output,
        prompt=args.prompt,
        tokenizer_path=args.tokenizer_path,
    )


if __name__ == "__main__":
    main()
