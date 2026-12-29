"""Ascend ACL physical pages with stable virtual addresses for fixed NPUGraph I/O.

Opt-in adapter for the CANN 9.2 / torch_npu 2.10 stack. A tensor here is a
non-owning view. Synchronize, release all consumers, then tear down the mappings.
"""
import ctypes as C

import torch


class _Properties(C.Structure):
    # aclrtPhysicalMemProp, including the embedded aclrtMemLocation.
    _fields_ = [("handle", C.c_int), ("allocation", C.c_int), ("attr", C.c_int),
                ("id", C.c_uint32), ("location", C.c_int), ("reserve", C.c_uint64)]


class AscendVMM:
    def __init__(self, device, *, attr=4):
        import torch_npu

        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index != torch.npu.current_device():
            raise ValueError("VMM requires the worker's current NPU device")
        self.api = C.CDLL("libascendcl.so")
        self._storage = torch_npu._C._construct_storage_from_data_pointer
        self._tensor = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata
        self.prop = _Properties(0, 0, attr, self.device.index, 1, 0)
        P, S, U = C.c_void_p, C.c_size_t, C.c_uint64
        for name, args in (
            ("ReserveMemAddress", (C.POINTER(P), S, S, P, U)),
            ("ReleaseMemAddress", (P,)),
            ("MemGetAllocationGranularity", (C.POINTER(_Properties), C.c_int, C.POINTER(S))),
            ("MallocPhysical", (C.POINTER(P), S, C.POINTER(_Properties), U)),
            ("FreePhysical", (P,)), ("MapMem", (P, S, S, P, U)), ("UnmapMem", (P,)),
        ):
            func = getattr(self.api, "aclrt" + name)
            func.argtypes, func.restype = args, C.c_int
        size = S()
        self.call("MemGetAllocationGranularity", C.byref(self.prop), 0, C.byref(size))
        self.granularity = size.value
        if not self.granularity:
            raise RuntimeError("invalid device mapping granularity")

    def call(self, name, *args):
        rc = getattr(self.api, "aclrt" + name)(*args)
        if rc:
            raise RuntimeError(f"aclrt{name} returned {rc}")

    def reserve(self, size):
        ptr = C.c_void_p()
        self.call("ReserveMemAddress", C.byref(ptr), size, 0, None, 0)
        return ptr.value

    def release(self, ptr):
        self.call("ReleaseMemAddress", ptr)

    def alloc(self, size):
        ptr = C.c_void_p()
        self.call("MallocPhysical", C.byref(ptr), size, C.byref(self.prop), 0)
        return ptr.value

    def free(self, page):
        self.call("FreePhysical", page)

    def map(self, address, size, page):
        self.call("MapMem", address, size, 0, page, 0)

    def unmap(self, address):
        self.call("UnmapMem", address)

    def tensor(self, address, nbytes):
        meta = dict(data_ptr=address, device=self.device, nbytes=nbytes, dtype=torch.bfloat16,
                    size=torch.Size((nbytes//2,)), stride=(1,), storage_offset=0)
        view = self._tensor(meta, self._storage(address, self.device, nbytes))
        if (view.data_ptr() != address or view.nbytes != nbytes or view.device != self.device
                or not view.is_contiguous() or view.dtype != torch.bfloat16):
            raise RuntimeError("unexpected NPU external storage layout")
        return view

    def sync(self):
        torch.npu.synchronize()


@torch.inference_mode()
def probe(device):
    """Exercise new pages, aliasing and read-after-remap before model loading."""
    failures = []
    for attr in (4, 1, 5):
        try:
            vm = AscendVMM(device, attr=attr)
            size = max(vm.granularity, 2 << 20)
            ptr = vm.reserve(2*size)
            try:
                page = vm.alloc(size)
            except Exception:
                vm.release(ptr)
                raise
            break
        except (AttributeError, RuntimeError) as exc:
            failures.append(str(exc))
    else:
        raise RuntimeError(f"Ascend virtual memory unavailable: {failures}")

    pages = [page]
    mapped = set()
    try:
        vm.map(ptr, size, page)
        mapped.add(ptr)
        x = vm.tensor(ptr, size)
        x.fill_(7)
        vm.sync()
        try:
            vm.map(ptr+size, size, page)
        except RuntimeError:
            alias = False
        else:
            mapped.add(ptr+size)
            y = vm.tensor(ptr+size, size)
            alias = bool((y == 7).all().item())
            del y
            vm.sync()
            vm.unmap(ptr+size)
            mapped.remove(ptr+size)
        other = vm.alloc(size)
        pages.append(other)
        vm.map(ptr+size, size, other)
        mapped.add(ptr+size)
        y = vm.tensor(ptr+size, size)
        y.fill_(11)
        stream = torch.npu.Stream(device=device)
        vm.sync()
        with torch.npu.stream(stream):
            out = x[:1024].clone()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                out.copy_(x[:1024])
            graph.replay()
            if out[0].item() != 7:
                raise RuntimeError("first graph read failed")
            vm.sync()
            for addr in (ptr, ptr+size):
                vm.unmap(addr)
                mapped.remove(addr)
            vm.map(ptr, size, other)
            mapped.add(ptr)
            graph.replay()
            if out[0].item() != 11:
                raise RuntimeError("stale device read after virtual page remap")
            del graph, out
        del x, y
        return dict(attr=attr, granularity=vm.granularity, alias=alias, remap=True)
    finally:
        vm.sync()
        for addr in mapped:
            vm.unmap(addr)
        for handle in pages:
            vm.free(handle)
        vm.release(ptr)


if __name__ == "__main__":
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    print("VMM_PROBE", probe(torch.device("npu:0")), flush=True)
