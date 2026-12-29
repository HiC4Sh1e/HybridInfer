"""CPU integration probe. Exercise upstream control flow, without weights or device arithmetic."""
import sys
from types import SimpleNamespace as N
from unittest.mock import Mock, patch

import torch
import triton

from hybridinfer.models.ds41_single import DS41Single
from hybridinfer.backends.vllm_ascend.ascend950.dspark import Draft
from hybridinfer.backends.vllm_ascend.ascend950.pages import Pages
from hybridinfer.backends.vllm_ascend.ascend950.rank import RankTarget, _layout


def main():
    # Device-free Triton builds may raise SystemError instead of RuntimeError on an arch probe.
    with patch.object(triton.runtime.driver.active, "get_current_target", side_effect=RuntimeError("CPU")):
        import vllm_ascend.worker.v2.attn_utils  # noqa: F401
        from vllm_ascend.attention.dsa_v41 import _request_counts, compressed_slot_mapping
        from vllm_ascend.models.deepseek_v41.low_latency import executor
        from vllm_ascend.models.deepseek_v41.dspark import DSparkDeepseekV41ForCausalLM
        from vllm_ascend.models.deepseek_v41.model import AscendDeepseekV41LLMForCausalLM as Language
        from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM as Wrapper
        from vllm.forward_context import override_forward_context
        from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, FullAttentionManager
        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheSpec, ManagerConfig

    calls = []

    def build(*, common_attn_metadata, **kwargs):
        m = common_attn_metadata
        n = m.num_actual_tokens
        prefill = bool(m.is_prefilling[0])
        assert m.seq_lens.tolist() == [m.positions[-1].item()+1]
        assert m.query_start_loc.tolist() == [0, n]
        assert m.slot_mapping.tolist() == [8 + i for i in m.positions.tolist()]
        expected = [s // 2 if s % 2 else -1 for s in m.slot_mapping.tolist()]
        assert compressed_slot_mapping(m.slot_mapping, 2).tolist() == expected
        decodes, decode_rows, prefills, prefill_rows = _request_counts(m, 1)
        assert (prefill_rows, decode_rows) == ((n, 0) if prefill else (0, n))
        assert m.causal == (n != 5)
        calls.append((prefill, n))
        return N(swa=N(num_reqs=1, num_actual_reqs=1, num_prefills=prefills, num_decodes=decodes,
                       causal=m.causal, global_metadata=None, dcp_read_layout=None, replay_block_table=None,
                       is_runtime_idle_dp=False, num_actual_tokens=n, num_input_tokens=n))

    group = N(layer_names=["swa"], metadata_builders=[object()], get_metadata_builder=lambda _: object(),
              build_metadata=build)
    cfg = N(model_config=N(runner_type="generate", max_model_len=32), scheduler_config=N(enable_chunked_prefill=True),
            parallel_config=N(decode_context_parallel_size=1), compilation_config=N(static_forward_context={}))
    cache = KVCacheConfig(num_blocks=6, kv_cache_tensors=[], kv_cache_groups=[
        KVCacheGroup({key: KVCacheSpec(block_size=8)}, ManagerConfig(cls, cls.Params()), 8)
        for key, cls in (("swa", FullAttentionManager), ("ring", CircularBufferManager))])
    layer = N(layer_idx=0, engram=None, self_attn=N(v41_impl=N(_get_layer_metadata=lambda m: m["swa"])),
              hc_collapse=lambda hidden, mix: hidden[:, 0])
    core = N(_mtp_hidden_buffer=None, start_layer=0, end_layer=1, decoder_replay_layers=None, layers=[layer],
             hc_mult=4, shared_attention_state=Mock(), config=N(), aux_hidden_state_layers=(),
             norm=lambda state: state, embed_input_ids=lambda ids: ids[:, None].float())
    target = executor.TargetSpecializedDecoder(core)
    selected = []

    def run(ids, pos, intermediate, embeds, **kwargs):
        state = target.try_forward(ids, pos, intermediate, inputs_embeds=embeds, **kwargs)
        selected.append(state is not None)
        return state if state is not None else core.embed_input_ids(ids)

    # Delegate through both real public forward methods, intercept only the numerical model.
    language = N(model=run, use_flashmla=False)
    wrapper = N(language_model=lambda *a, **kw: Language.forward(language, *a, **kw))

    class Model:
        model = core
        token_lookback_depth = 3
        retire_engram_lookups = Mock()

        def prepare_engram_inputs(self, ids, pos, n, *, lookback_token_ids, query_start_loc, cg_mode):
            assert query_start_loc.tolist() == [0, n]
            assert lookback_token_ids.shape == (1, 3)
            return dict(engram_lookups={}, engram_mask=torch.ones(n, dtype=torch.bool))

        def __call__(self, **kw):
            hidden = Wrapper.forward(wrapper, **kw)
            return (hidden, [hidden]*3) if rank.draft else hidden

        def compute_logits(self, hidden):
            return torch.nn.functional.one_hot(hidden[:, 0].long() + 1, 129280).float()

    def context(meta, cfg, **kw):
        assert list(kw["slot_mapping"]) == ["swa", "ring"]
        assert kw["slot_mapping"]["ring"].eq(-1).all()
        return override_forward_context(N(attn_metadata=meta))

    def one_layer(strategy, layer, nxt, pos, hidden, mix, ids, mhc):
        return hidden, mix

    committed = []
    draft_core = N(layers={str(i): layer for i in range(3)}, use_sequence_parallel_moe=False)
    decoder = executor.DraftSpecializedDecoder(draft_core)

    class SyntheticDraft:
        model = staticmethod(decoder.try_forward)

        def __call__(self, **kw):
            return DSparkDeepseekV41ForCausalLM.forward(self, **kw)

        def compute_draft_logits(self, h):
            return torch.zeros(5, 129280)

        def markov_embed(self, ids):
            return ids

        def markov_bias(self, ids):
            return torch.nn.functional.one_hot(ids.long()+1, 129280).float()

        def combine_hidden_states(self, states):
            return states

        def precompute_and_store_context_kv(self, h, pos, slots):
            assert h.shape == (len(pos), 3)
            assert len(slots) == 3 and slots[0].tolist() == (pos+8).tolist()
            committed.extend(pos.tolist())

    def boot(model, first, ids, rows, **kwargs):
        if model is draft_core:
            return (ids[:, None, None].float(), None, None), None, None
        return None

    rank = RankTarget(Model(), cfg, cache, [[group], []], Pages(_layout(cfg, cache), 6, 32, "cpu", Mock()))
    worker = DS41Single(rank, 8, [])
    tp = N(rank_in_group=0, broadcast=lambda ids, src: ids)
    with patch("vllm.distributed.get_tp_group", return_value=tp), \
            patch("vllm.forward_context.set_forward_context", side_effect=context), \
            patch("vllm_ascend.ops.rotary_embedding.update_cos_sin"), \
            patch.object(executor, "is_specialized_decode_enabled", return_value=True), \
            patch.object(executor, "try_hc_boot_layer", side_effect=boot), \
            patch.object(executor, "try_forward_target_group", return_value=None), \
            patch.object(executor, "_run_single_layer", side_effect=one_layer):
        try:
            prompt = list(range(14))
            generated = worker.infer(dict(token_ids=prompt, max_new_tokens=3))
            assert generated["token_ids"] == [14, 15, 16]
            checked = worker.verify(prompt, [15, 16, 17, 18, 19])
            assert checked["verified"] == [15, 16, 17, 18, 19, 20]
            assert calls == [(True, 8), (True, 6), (False, 1), (False, 1), (True, 8), (True, 6), (False, 6)]
            assert selected == [False] * 6 + [True]
            assert Model.retire_engram_lookups.call_count == 7
            draft = rank.draft = Draft(SyntheticDraft(), 128799, set(), [])
            draft.cfg, draft.groups, draft.rows = cfg, rank.groups, [0, 0, 0]
            out = worker.infer(dict(token_ids=prompt, max_new_tokens=12, dspark=True))
            assert out["token_ids"] == list(range(14, 26))
            assert committed == list(range(25))
            assert calls[-4:] == [(False, 5), (False, 6)]*2
            assert worker.kv_stats()["active"] == 0
            # Execute the two graph bodies directly without claiming a capture.
            rank.set_step_graphs(True)
            step = rank.steps
            with rank.pages.reserve(30):
                for start in (13, 17):
                    positions = torch.arange(start, start+6)
                    ids = positions.int()
                    slots = rank.pages.slots(positions, start, 6)
                    got, = step._draft(ids[:5], positions[:5], slots[:, :5].contiguous())
                    assert got.tolist() == list(range(start+1, start+6))
                    tokens, *aux = step._verify(ids, positions, slots.contiguous(), ids[:3].view(1, 3))
                    assert tokens.tolist() == list(range(start+1, start+7)) and len(aux) == 3
            assert "vllm.v1.engine.llm_engine" not in sys.modules
            print("Direct DS41 control flow passed (CPU, synthetic one-layer math)", calls, selected)
        finally:
            worker.close()


if __name__ == "__main__":
    main()
