"""Experimental TP8 model-only smoke. Start one process per card using torchrun."""
from hybridinfer.experiments.benchmark_lengths import MIN_OUTPUT
import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path

import torch

from hybridinfer import create
from hybridinfer.backends.vllm_ascend.ascend950.compat import installed
from hybridinfer.backends.vllm_ascend.ascend950.options import engine_options
from hybridinfer.models.ds41 import digest
from vllm_ds41 import comparison_input


@contextmanager
def distributed_rank(options):
    if int(os.environ.get("WORLD_SIZE", 0)) != 8 or int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != 8:
        raise RuntimeError("launch one local process per device using torchrun --nproc-per-node=8")
    local = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    import torch_npu  # noqa: F401
    from vllm_ascend.utils import bootstrap_custom_op_env
    bootstrap_custom_op_env(include_vendor_lib=True)
    torch.npu.set_device(local)
    from vllm.config import set_current_vllm_config
    from vllm.config.compilation import CUDAGraphMode, CompilationConfig
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment, destroy_model_parallel, ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager
    from vllm_ascend.ascend_config import init_ascend_config
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
    from vllm_ascend.distributed.parallel_state import destroy_ascend_model_parallel, init_ascend_model_parallel
    from vllm_ascend.utils import adapt_patch, register_ascend_customop, register_ascend_fla_customop, set_potential_max_tokens

    # Only construct static configuration. No engine, worker, scheduler or model runner.
    graph = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                              decode_cudagraph_capture_request_sizes=[1])
    options = dict(options, distributed_executor_backend="external_launcher")
    cfg = EngineArgs(**options, compilation_config=graph).create_engine_config()
    with set_current_vllm_config(cfg), ExitStack() as cleanup:
        adapt_patch()
        from vllm_ascend import ops
        from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
        ops.register_dummy_fusion_op()
        if get_current_hardware_profile().supports(HardwareCapability.ATB_EXTENSIONS):
            from torch_npu.op_plugin.atb._atb_ops import _register_atb_extensions
            _register_atb_extensions()
        register_ascend_customop(cfg)
        init_ascend_config(cfg)
        set_potential_max_tokens(cfg)
        init_distributed_environment(8, rank, "env://", local, "hccl")
        cleanup.callback(destroy_distributed_environment)
        ensure_model_parallel_initialized(8, 1, 1, 1, backend="hccl")
        cleanup.callback(destroy_model_parallel)
        init_ascend_model_parallel(cfg.parallel_config, cfg.engram_config)
        cleanup.callback(destroy_ascend_model_parallel)
        init_device_properties_triton()
        register_ascend_fla_customop()
        init_workspace_manager(torch.device("npu", local))
        cleanup.callback(reset_workspace_manager)
        yield cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--tpot41", type=Path, required=True)
    parser.add_argument("--kv-gib", type=int, required=True, help="fixed memory budget per TP rank")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if args.kv_gib < 1:
        parser.error("provide a positive KV budget")
    profile = installed()["profile"]
    ids, reference = comparison_input(args.model_dir, args.tpot41, 6144)
    settings = engine_options(dict(model_dir=args.model_dir, prefill_chunk=2048,
                                   trust_remote_code=args.trust_remote_code))
    with distributed_rank(settings) as cfg:
        rank = torch.distributed.get_rank()
        worker = create(dict(model="ds41", backend="vllm-ascend", mode="direct",
                             vllm_config=cfg, kv_bytes=args.kv_gib << 30))
        try:
            result = worker.infer(dict(token_ids=ids, max_new_tokens=MIN_OUTPUT, ignore_eos=True))
            actual = digest(result["token_ids"])
            if rank == 0:
                print(json.dumps(dict(profile=profile, output_digest=actual, matches_tp8=actual == reference,
                                      kv=worker.kv_stats(), stats=result["stats"])), flush=True)
            if actual != reference:
                raise RuntimeError("direct greedy generation differs from the archived TP8 output")
            gold = result["token_ids"]
            probe = worker.verify(ids, gold[1:6])
            if probe["first"] != gold[0] or probe["target"] != gold[1:7]:
                raise RuntimeError("T=6 target verification differs from sequential greedy decoding")
            if rank == 0:
                print("T=6 agrees with T=1 for five teacher-forced candidates and bonus", flush=True)
        finally:
            worker.close()


if __name__ == "__main__":
    main()
