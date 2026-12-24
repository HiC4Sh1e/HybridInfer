"""Three-layer DSpark for direct DS41 ranks. No runner state or vLLM scheduler."""
from copy import copy

import torch


def load_draft(network, cfg):
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model
    from vllm.v1.worker.gpu.spec_decode.utils import get_parallel_drafting_token_id
    from vllm_ascend.ops.fused_moe.mega_moe_context import try_share_dspark_mega_moe_buffer

    layers = tuple(cfg.model_config.hf_text_config.dspark_target_layer_ids)
    if layers != (37, 38, 39):
        raise ValueError("this DS41 adapter needs target auxiliary layers 37, 38, 39")
    target_names = set(get_layers_from_vllm_config(cfg, AttentionLayerBase))
    model = load_dspark_model(network, cfg).eval()
    draft_cfg = cfg.speculative_config.draft_model_config
    try_share_dspark_mega_moe_buffer(network, model, cfg, draft_cfg, context_kv_only=False)
    if hasattr(model, "post_process"):
        model.post_process(cfg)
    if hasattr(model, "configure_target_aux_hidden_capture"):
        model.configure_target_aux_hidden_capture(network)
    network.set_aux_hidden_state_layers(layers)
    cache_names = model.get_draft_kv_cache_layer_names()
    attn = get_layers_from_vllm_config(cfg, AttentionLayerBase)
    names = set(attn) - target_names
    if len(cache_names) != 3 or not names.issuperset(cache_names):
        raise RuntimeError("draft did not register its three SWA caches in the rank config")
    for name in names:
        attn[name].is_draft_layer = True
    return Draft(model, get_parallel_drafting_token_id(draft_cfg.hf_config), names, cache_names)


class Draft:
    def __init__(self, model, noise, names, cache_names):
        self.model, self.noise, self.names = model, noise, names
        self.cache_names = cache_names
        self.pending = None

    def bind(self, cfg, device, cache, sizes):
        from vllm.compilation.backends import set_model_tag
        from vllm.config import set_current_vllm_config
        from vllm.v1.worker.gpu.attn_utils import init_attn_backend
        owners = {name: i for i, group in enumerate(cache.kv_cache_groups) for name in group.layer_names}
        self.rows = [owners[name] for name in self.cache_names]
        self.cfg = copy(cfg)
        self.cfg.attention_config = copy(cfg.attention_config)
        self.cfg.attention_config.use_non_causal = True
        with set_current_vllm_config(self.cfg), set_model_tag("dspark_head"):
            self.groups, _, _ = init_attn_backend(cache, self.cfg, device, active_layer_names=self.names,
                                                  kernel_block_sizes=sizes)

    def stage(self, output, positions, slots):
        if not isinstance(output, tuple) or len(output[1]) != 3:
            raise RuntimeError("missing DSpark target auxiliary hidden states")
        self.pending = output[1], positions, slots

    def commit(self, count, *, full_graph=None):
        aux, positions, slots = self.pending
        self.pending = None
        if not 1 <= count <= positions.numel():
            raise ValueError("invalid number of committed target rows")
        if full_graph is not None and count == positions.numel() == 6:
            full_graph(positions, slots, *aux)
            return
        self.store(positions[:count], slots[:, :count], *(h[:count] for h in aux))

    def store(self, positions, slots, *aux):
        joined = torch.cat(aux, dim=-1)
        states = self.model.combine_hidden_states(joined)
        # Overwrite only rows whose tokens have been verified. Stale candidate
        # slots beyond the new sequence length are invisible to the next step.
        self.model.precompute_and_store_context_kv(
            states, positions, [slots[row].int() for row in self.rows])
        return ()

    def chain(self, hidden, anchor, pick):
        base = self.model.compute_draft_logits(hidden)
        tokens, previous = [], anchor
        for i in range(5):
            bias = self.model.markov_bias(self.model.markov_embed(previous))
            logits = base[i:i+1] + bias if base is not None and bias is not None else None
            if logits is not None and hasattr(self.model, "apply_output_logit_transform"):
                logits = self.model.apply_output_logit_transform(logits)
            previous = pick(logits, 1, anchor.device)
            tokens.append(previous)
        return (torch.cat(tokens),)
