"""JSON restart contract for trusted, identical local decoders."""
from base64 import b64decode, b64encode
from dataclasses import dataclass
import hashlib

import torch

from .cache import Cursor, PrefixStore, WindowPages, decode_ids, encode_ids


def _model_tag(engine):
    cfg = engine.config
    identity = (cfg.heads, cfg.dim, cfg.vocab_size, cfg.window, cfg.layers, str(engine.dtype))
    digest = hashlib.sha256(repr(identity).encode())
    for name, t in engine.model.state_dict().items():
        digest.update(name.encode())
        digest.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _pack(blob):
    return b64encode(blob).decode("ascii")


def pack_page(page):
    return _pack(page.cpu().contiguous().view(torch.uint8).numpy().tobytes())


def unpack_page(data, template):
    raw = bytearray(b64decode(data, validate=True))
    if len(raw) != template.nbytes:
        raise ValueError("corrupt KV page")
    page = torch.frombuffer(raw, dtype=template.dtype).view_as(template)
    if not torch.isfinite(page).all().item():
        raise ValueError("non-finite KV page")
    return page


@torch.inference_mode()
def export_state(engine):
    """Export only referenced pages, including unconsumed anchors."""
    pages = engine.pages
    used = [i for i,n in enumerate(pages.refs) if n]
    remap = {page: i for i,page in enumerate(used)}

    def row(cursor):
        return [remap[cursor.page], cursor.length, cursor.anchor.item(), cursor.fresh]

    if not all(type(key) in (str,int) for key in engine.active_ids):
        raise ValueError("restart requires string or integer request IDs")
    return dict(version=1, model=_model_tag(engine), serial=engine._serial,
                pages=[pack_page(pages.data[i]) for i in used],
                prefixes=[[_pack(k),row(c)] for k,c in engine.prefixes.entries.items()],
                active=[[k,row(c)] for k,c in engine._active.items()])


@dataclass
class _RestoredState:
    active: dict
    pages: WindowPages
    prefixes: PrefixStore
    serial: int

    def install(self, engine):
        # A single-owner worker runs no request callbacks during the swap.
        engine._packed = None
        engine._active = self.active
        engine.pages = self.pages
        engine.prefixes = self.prefixes
        engine._serial = self.serial


def import_state(engine, state):
    prepare_state(engine, state).install(engine)


@torch.inference_mode()
def prepare_state(engine, state):
    """Stage all device resources so a scheduler can also check row metadata."""
    engine._require_open()
    if state.get("version") != 1 or state.get("model") != _model_tag(engine):
        raise ValueError("model, dtype or restart version mismatch")
    cfg = engine.config
    if len(state["prefixes"]) > cfg.prefix_capacity or len(state["active"]) > cfg.max_batch_size:
        raise ValueError("restart exceeds cache or batch capacity")
    if type(state["serial"]) is not int or state["serial"] < 0:
        raise ValueError("invalid request counter")
    pool = WindowPages(cfg, engine.device, engine.dtype)
    if len(state["pages"]) > pool.capacity:
        raise ValueError("invalid page count")
    for i, data in enumerate(state["pages"]):
        pool.data[i].copy_(unpack_page(data, pool.data[i]))

    def restore(fields):
        page, length, token, fresh = fields
        if (type(page) is not int or not 0 <= page < len(state["pages"]) or
                type(length) is not int or not 1 <= length <= cfg.max_seq_len or
                type(token) is not int or not 0 <= token < cfg.vocab_size or
                type(fresh) is not bool):
            raise ValueError("invalid cursor")
        pool.refs[page] += 1
        anchor = torch.tensor(token, dtype=torch.long, device=engine.device)
        return Cursor(page, length, anchor, fresh)

    prefixes = PrefixStore(cfg.prefix_capacity, pool)
    for encoded, fields in state["prefixes"]:
        key = b64decode(encoded, validate=True)
        cur = restore(fields)
        if (not cur.fresh or cur.length*4 != len(key) or key in prefixes.entries
                or encode_ids(decode_ids(key), cfg) != key):
            raise ValueError("invalid cached prefix")
        prefixes.entries[key] = cur

    active = {}
    for rid, fields in state["active"]:
        if type(rid) not in (int,str) or rid in active:
            raise ValueError("invalid request ID")
        active[rid] = restore(fields)

    if not all(pool.refs[:len(state["pages"])]):
        raise ValueError("unreferenced restart page")
    pool.free = [i for i in pool.free if not pool.refs[i]]
    engine.synchronize()
    return _RestoredState(active, pool, prefixes, state["serial"])
