#!/usr/bin/env python3
"""CPU-only unit tests for Mistral5 SM80 patches (CUDA_VISIBLE_DEVICES="")."""
from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch


def _fake_sm80_platform():
    plat = MagicMock()
    plat.is_cuda.return_value = True
    plat.is_device_capability.side_effect = lambda cap: cap == 80
    plat.is_device_capability_family.side_effect = lambda cap: cap == 80
    plat.support_deep_gemm.return_value = False
    return plat


class TestMistral5Sm80Patches(unittest.TestCase):
    def test_mxfp4_min_capability_and_sm80_override(self) -> None:
        from vllm.models.mistral.mistral_large5.nvidia import mxfp4_routed_experts as m

        self.assertEqual(m.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.get_min_capability(), 80)
        self.assertEqual(m.MistralBf16Mxfp4Mxfp8RoutedExpertsConfig.get_min_capability(), 80)

        nano_quant_cfg = {
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MXFP8",
                "kv_cache_quant_algo": None,
                "exclude_modules": ["*lm_head"],
                "packed_mxfp4_routed_experts": True,
            },
        }
        with patch.object(m, "current_platform", _fake_sm80_platform()):
            ov = m.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.override_quantization_method(
                nano_quant_cfg, user_quant=None
            )
            self.assertEqual(ov, m.ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION)

    def test_bf16_trunk_and_humming_mxfp4_moe_dispatch_on_sm80(self) -> None:
        from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
        from vllm.models.mistral.mistral_large5.nvidia import mxfp4_routed_experts as m
        from vllm.models.mistral.mistral_large5.nvidia.moe import RoutedExperts

        cfg = m.MistralBf16Mxfp4Mxfp8RoutedExpertsConfig.from_config(
            {
                "quant_method": m.ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION,
                "quantization": {
                    "quant_algo": "MXFP8",
                    "kv_cache_quant_algo": None,
                    "exclude_modules": ["*lm_head"],
                    "packed_mxfp4_routed_experts": True,
                },
            }
        )
        self.assertTrue(cfg.packed_routed_experts)

        fake_linear = MagicMock(spec=LinearBase)
        fake_experts = MagicMock(spec=RoutedExperts)
        fake_experts.moe_config = MagicMock()
        with patch.object(m, "current_platform", _fake_sm80_platform()), patch.object(
            m, "Mxfp4MoEMethod", return_value="MOCK_MXFP4_METHOD"
        ) as mock_moe:
            self.assertIsInstance(cfg.get_quant_method(fake_linear, "layers.0.attn"), UnquantizedLinearMethod)
            res = cfg.get_quant_method(fake_experts, "layers.12.routed_experts")
            self.assertEqual(res, "MOCK_MXFP4_METHOD")
            mock_moe.assert_called_once_with(moe=fake_experts.moe_config)

    def test_indexer_cache_row_bf16_on_sm80(self) -> None:
        from vllm.models.mistral.mistral_large5.nvidia import ampere_indexer as ai
        from vllm.models.mistral.mistral_large5.nvidia.indexer import indexer_cache_row

        fake_cfg = SimpleNamespace(index_head_dim=128, dsa_fp8_indexer=True)
        with patch.object(ai, "current_platform", _fake_sm80_platform()):
            self.assertTrue(ai.use_sm80_bf16_indexer())
            dim, dtype = indexer_cache_row(fake_cfg)
            self.assertEqual((dim, dtype), (128, torch.bfloat16))

    def test_mla_indexer_native_decode_flattening_on_sm80(self) -> None:
        from vllm.v1.attention.backends.mla import indexer as mla_idx

        with patch.object(mla_idx, "current_platform", _fake_sm80_platform()):
            self.assertTrue(mla_idx._supports_native_decode(1))
            self.assertFalse(mla_idx._supports_native_decode(2))
            self.assertFalse(mla_idx._supports_native_decode(4))

    def test_ampere_indexer_custom_op_registered(self) -> None:
        from vllm.models.mistral.mistral_large5.nvidia import ampere_indexer as ai

        self.assertTrue(hasattr(torch.ops.vllm, "mistral_large5_ampere_sparse_attn_indexer"))
        self.assertIsNotNone(ai.MistralAmpereSparseAttnIndexer)

    def test_mistral_config_sm80_defaults(self) -> None:
        from vllm.model_executor.models import config as model_cfg_mod

        text_cfg = SimpleNamespace(index_topk=2048, dsa_fp8_indexer=True, index_kv_dtype="fp8")
        draft_text = SimpleNamespace(index_topk=2048, dsa_fp8_indexer=True, index_kv_dtype="fp8")
        vllm_cfg = SimpleNamespace(
            kernel_config=SimpleNamespace(enable_flashinfer_autotune=True, moe_backend="auto"),
            compilation_config=SimpleNamespace(_attention_ops=[], splitting_ops=[]),
            model_config=SimpleNamespace(hf_text_config=text_cfg, multimodal_config=None),
            cache_config=SimpleNamespace(cache_dtype="auto", user_specified_block_size=False, block_size=16),
            speculative_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(hf_text_config=draft_text)
            ),
        )
        with patch.object(model_cfg_mod, "current_platform", _fake_sm80_platform()), patch.object(
            model_cfg_mod.HybridAttentionMambaModelConfig, "verify_and_update_config"
        ), patch.object(
            model_cfg_mod, "_set_deepseek_indexer_logits_dtype"
        ), patch(
            "vllm.models.mistral.mistral_large5.nvidia.fp8_scales.exclude_ml5_modules_without_fp8_scales"
        ):
            model_cfg_mod.MistralLarge5ForCausalLMConfig.verify_and_update_config(vllm_cfg)

        self.assertEqual(vllm_cfg.kernel_config.moe_backend, "humming")
        self.assertEqual(vllm_cfg.cache_config.cache_dtype, "bfloat16")
        self.assertEqual(vllm_cfg.cache_config.block_size, 64)
        self.assertFalse(text_cfg.dsa_fp8_indexer)
        self.assertEqual(text_cfg.index_kv_dtype, "bf16")
        self.assertFalse(draft_text.dsa_fp8_indexer)
        self.assertEqual(draft_text.index_kv_dtype, "bf16")

    def test_real_nemochonk_nano_params_on_sm80(self) -> None:
        from pathlib import Path

        ckpt_env = os.environ.get("ML5_TEST_CKPT", "").strip()
        if not ckpt_env:
            self.skipTest("Set ML5_TEST_CKPT=/path/to/checkpoint to run real params.json check")
        model_dir = Path(ckpt_env)
        if not (model_dir / "params.json").is_file():
            self.skipTest(f"params.json not present in {model_dir}")

        from vllm.models.mistral.mistral_large5.nvidia import mxfp4_routed_experts as m
        from vllm.transformers_utils.config import get_config

        hf_cfg = get_config(str(model_dir), trust_remote_code=False, config_format="mistral")
        self.assertIn("MistralLarge5ForConditionalGeneration", hf_cfg.architectures)
        quant_cfg = hf_cfg.quantization_config
        self.assertEqual(quant_cfg["quant_method"], "modelopt")
        self.assertTrue(quant_cfg["quantization"]["packed_mxfp4_routed_experts"])

        with patch.object(m, "current_platform", _fake_sm80_platform()):
            override = m.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.override_quantization_method(
                quant_cfg, user_quant=None
            )
            self.assertEqual(override, m.ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION)
            cfg = m.MistralBf16Mxfp4Mxfp8RoutedExpertsConfig.from_config(quant_cfg)
            self.assertTrue(cfg.packed_routed_experts)

    def test_sparse_mqa_supports_sm80(self) -> None:
        from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import MistralSparseMQABackend
        from vllm.platforms.interface import DeviceCapability

        self.assertTrue(MistralSparseMQABackend.supports_compute_capability(DeviceCapability(8, 0)))
        self.assertTrue(MistralSparseMQABackend.supports_compute_capability(DeviceCapability(9, 0)))
        self.assertTrue(MistralSparseMQABackend.supports_compute_capability(DeviceCapability(10, 0)))
        self.assertFalse(MistralSparseMQABackend.supports_compute_capability(DeviceCapability(7, 5)))

    def test_reasoning_config_resolves_mistral_special_tokens(self) -> None:
        from pathlib import Path

        ckpt_env = os.environ.get("ML5_TEST_CKPT", "").strip()
        if not ckpt_env:
            self.skipTest("Set ML5_TEST_CKPT=/path/to/checkpoint to run real tekken.json check")
        model_dir = Path(ckpt_env)
        if not (model_dir / "tekken.json").is_file():
            self.skipTest(f"tekken.json not present in {model_dir}")

        from vllm.config.reasoning import ReasoningConfig
        from vllm.tokenizers import get_tokenizer

        tok = get_tokenizer(str(model_dir), tokenizer_mode="mistral")
        rcfg = ReasoningConfig(
            reasoning_parser="mistral",
            reasoning_start_str="[THINK]",
            reasoning_end_str=(
                "\n\nConsidering the limited time by the user, I have to give "
                "the solution based on the thinking directly now.\n[/THINK]\n\n"
            ),
        )
        with patch("vllm.config.reasoning.cached_tokenizer_from_config", return_value=tok):
            rcfg.initialize_token_ids(MagicMock())

        self.assertTrue(rcfg.enabled)
        self.assertEqual(rcfg.reasoning_start_token_ids, [34])
        self.assertEqual(rcfg.natural_reasoning_end_token_ids, [35])
        self.assertIn(35, rcfg.reasoning_end_token_ids)
        self.assertNotIn(40002, rcfg.reasoning_end_token_ids)

    def test_ml5_marlin_mxfp8_eligibility_and_exclusions(self) -> None:
        from vllm.model_executor.layers.linear import LinearBase
        from vllm.models.mistral.mistral_large5.nvidia import ml5_marlin_mxfp8 as mm

        lin = MagicMock(spec=LinearBase)
        lin.input_size_per_partition = 3072
        lin.output_size_per_partition = 3072
        for ok_pfx in (
            "language_model.model.layers.0.self_attn.wqkv_gate",
            "language_model.model.layers.3.self_attn.qkv_proj",
            "language_model.model.layers.3.self_attn.o_proj",
            "language_model.model.layers.0.mlp.w1",
            "language_model.model.layers.3.mlp.shared_experts.w2",
            "model.eagle_linear",
        ):
            self.assertTrue(mm.is_eligible_ml5_marlin_dense(lin, ok_pfx), ok_pfx)

        for ex_pfx in (
            "language_model.model.embed_tokens",
            "language_model.lm_head",
            "vision_encoder.transformer.layers.0.feed_forward.w1",
            "language_model.model.layers.3.mlp.gate",
            "language_model.model.layers.3.self_attn.indexer.wq_b",
            "language_model.model.layers.0.self_attn.conv1d",
            "language_model.model.layers.0.self_attn.w_decay_beta",
        ):
            self.assertFalse(mm.is_eligible_ml5_marlin_dense(lin, ex_pfx), ex_pfx)

        # ReplicatedLinear only sets input_size/output_size (no *_per_partition)
        class _FakeReplicatedLinear(LinearBase):
            def __init__(self, k: int, n: int) -> None:
                self.input_size = k
                self.output_size = n

        rep_down = _FakeReplicatedLinear(5632, 1536)
        rep_up = _FakeReplicatedLinear(1536, 5632)
        self.assertTrue(
            mm.is_eligible_ml5_marlin_dense(
                rep_down, "language_model.model.layers.3.mlp.routed_expert_down_proj"
            )
        )
        self.assertTrue(
            mm.is_eligible_ml5_marlin_dense(
                rep_up, "language_model.model.layers.3.mlp.routed_expert_up_proj"
            )
        )

    def test_mtp_skips_throwaway_embed_and_lm_head(self) -> None:
        import inspect
        from vllm.models.mistral.mistral_large5.nvidia import mtp as mtp_mod

        src = inspect.getsource(mtp_mod)
        self.assertIn("self.embed_tokens: VocabParallelEmbedding | None = None", src)
        self.assertIn("self.lm_head: ParallelLMHead | None = None", src)
        self.assertFalse(mtp_mod.MistralLarge5MTP.has_own_embed_tokens)
        self.assertFalse(mtp_mod.MistralLarge5MTP.has_own_lm_head)

    def test_ml5_fitq_moe_prefix_mapping(self) -> None:
        from vllm.models.mistral.mistral_large5.nvidia import ml5_fitq_moe as fm

        manifest = {
            "num_backbone_blocks": 40,
            "layers": {"3": {}, "37": {}, "mtp": {}},
        }
        self.assertEqual(
            fm._prefix_to_layer_key("language_model.model.layers.3.mlp.experts.routed_experts", manifest),
            "3",
        )
        self.assertEqual(
            fm._prefix_to_layer_key("model.layers.40.mlp.experts.routed_experts", manifest),
            "mtp",
        )
        self.assertIsNone(
            fm._prefix_to_layer_key("language_model.model.layers.5.mlp.experts.routed_experts", manifest)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
