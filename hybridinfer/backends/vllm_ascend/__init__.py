"""DeepSeek-V4.1 on vLLM-Ascend. Never import the accelerator stack at discovery."""


def create(config):
    from .engine import create as make_worker

    return make_worker(config)
