"""CPU backend. Importing the virtual clock does not load the torch runtime."""


def create(config):
    from .local import create as make_worker
    return make_worker(config)
