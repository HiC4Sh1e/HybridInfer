import importlib
import unittest
from unittest.mock import Mock, patch

from hybridinfer import create, available_backends
from hybridinfer.models.ds41 import digest, validate


class Composition(unittest.TestCase):
    def test_local_roundtrip(self):
        cfg = dict(model="local",backend="torch",device="cpu")
        worker = create(cfg)
        try:
            self.assertTrue(worker.health())
            self.assertEqual(len(worker.infer(dict(token_ids=[3,4],max_new_tokens=2))["token_ids"]),2)
            self.assertEqual(cfg["model"],"local")
        finally:
            worker.close()

    def test_hardware_extension_and_cleanup(self):
        worker = Mock(spec=["infer","health","close"])
        factory = Mock(return_value=worker)
        options = dict(model="ds41",backend="alternate",max_slots=4)
        created = create(options,extensions={("ds41","alternate"):factory})
        self.assertIs(created,worker)
        factory.assert_called_once_with(dict(max_slots=4))
        self.assertNotIn(("ds41","alternate"),available_backends())
        with self.assertRaises(ValueError):
            create(options)
        with self.assertRaises(ValueError):
            create(dict(model="ds41",backend="ascend950"),
                   extensions={("ds41","ascend950"):factory})
        bad = Mock(spec=["close"])
        with self.assertRaises(TypeError):
            create(options,extensions={("ds41","alternate"):lambda _:bad})
        bad.close.assert_called_once()

    def test_hardware_route_is_the_original_worker(self):
        from hybridinfer import ds41_runtime
        self.assertIs(ds41_runtime,importlib.import_module("hybridinfer.backends.ascend950.ds41_runtime"))
        with patch.object(ds41_runtime,"create",return_value=Mock(spec=["infer","health","close"])) as maker:
            self.assertIs(create(dict(model="ds41",backend="ascend950",model_dir="x")),maker.return_value)
            maker.assert_called_once_with({"model_dir":"x"})
        for name in ("ds41","ds41_pages","ds41_moe","ds41_prefill","ds41_prefill_graph","ds41_batch"):
            self.assertIs(importlib.import_module("hybridinfer."+name),
                          importlib.import_module("hybridinfer.backends.ascend950."+name))

    def test_model_contract(self):
        from hybridinfer import ds41
        self.assertIs(ds41.digest,digest)
        self.assertIs(ds41.validate,validate)
        with self.assertRaises(ValueError):
            validate([3],3,4096)
        with self.assertRaises(ValueError):
            create({"backend":"torch"})
