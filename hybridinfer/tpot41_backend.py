"""Optional bridge to an installed TPOT41. No model or operator source is vendored."""
from __future__ import annotations


class TPOT41Backend:
    """Collective, single-request adapter for eight existing HCCL workers.

    Call infer on every rank with identical validated inputs. Process group
    startup, tokenizer, request broadcasting and shutdown belong to the caller.
    """

    def __init__(self, runtime):
        if runtime.world != 8:
            raise ValueError("TPOT41 requires exactly eight ranks")
        self.runtime = runtime

    def health(self):
        return self.runtime is not None

    def infer(self, request):
        runtime = self.runtime
        if runtime is None:
            raise RuntimeError("closed")
        ids, limit = request["token_ids"], request.get("max_new_tokens", 32)
        if type(limit) is not int or limit < 1:
            raise ValueError("max_new_tokens must be positive")
        if not isinstance(ids,list) or not ids or any(type(i) is not int or i<0 for i in ids):
            raise ValueError("expected one non-empty list of token ids")
        if len(ids) + limit + 16 > runtime.stop_pos - runtime.start_pos:
            raise ValueError("request would cause TPOT41 to truncate the prompt")
        if hasattr(runtime, "tokenizer"):
            vocab = runtime.tokenizer.get_vocab_size()
            if max(ids) >= vocab:
                raise ValueError("token id outside tokenizer vocabulary")
        tokens = []
        for chunk,done,stats in runtime.generate_stream(ids,max_new_tokens=limit):
            tokens.extend(chunk)
            if done:
                return {"token_ids":tokens,"stats":stats,"backend":"tpot41"}
        raise RuntimeError("TPOT41 finished without completion metadata")

    def close(self):
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None


def create(config):
    """Import TPOT41 only inside a correctly initialized TPOT41 worker."""
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size()!=8 or dist.get_backend()!="hccl":
        raise RuntimeError("initialize an eight-rank HCCL group before creating this adapter")
    from engine import TPOTEngine
    return TPOT41Backend(TPOTEngine(config["model_dir"],max_seq_len=config.get("max_seq_len",524288)))
