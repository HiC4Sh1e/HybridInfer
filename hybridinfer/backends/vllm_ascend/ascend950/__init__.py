"""Ascend 950 model executor and optional full-engine comparison."""


def create(config):
    mode = config.pop("mode", "direct")
    if mode == "direct":
        from .rank import create as make_worker
    elif mode == "engine":
        from .engine import create as make_worker
    else:
        raise ValueError("vllm-ascend mode must be direct or engine")
    return make_worker(config)
