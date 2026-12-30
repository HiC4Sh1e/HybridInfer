"""CPU fixtures for TP8 diagnostic buffers. No weights or Ascend libraries."""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from benchmarks import ds41_four_keys as keys
from benchmarks.ds41_key_layout import MIB, check_layout, owned_rows


def image():
    # Rank 1 owns T6 rows 2,3. They straddle a block boundary. Other rows
    # deliberately contain junk. Four holes precede a *live* block zero.
    pos, pad = 1021, 1536
    ws = torch.empty(29*MIB + 8*6*527360*4, dtype=torch.uint8)
    p = ws[:4096].view(torch.int32).zero_().numpy()
    p[504:506], p[512:515] = [8, 4], [53, 8, pos]
    ids = ws[4096:4128].view(torch.int32).numpy()
    ids[:] = [0, 0, 0, 0, 0, 70, 127, 128]
    allowed = torch.full((6, pad//8), 999, dtype=torch.int32)
    allowed[2:4].zero_()
    allowed[2, [0, 127]] = 1
    allowed[3, [70, 128]] = 1
    masks = ws[65536:65536+6*pad//2].view(torch.int32).reshape(6, -1).fill_(777)
    masks[2:4, :4].zero_()
    masks[2:4, 4:8] = allowed[2:4, [0, 70, 127, 128]]
    bank = torch.arange(pad, dtype=torch.bfloat16).reshape(1, pad, 1).expand(-1, -1, 128).contiguous()
    packed = ws[2*MIB:2*MIB+8*2048].view(torch.bfloat16).reshape(8, 8, 128)
    packed[:] = bank.reshape(-1, 8, 128)[torch.tensor(ids, dtype=torch.long)]
    packed[7, 1:].fill_(77)  # Invisible tail.
    state = SimpleNamespace(pad=pad, allowed=allowed, keys=bank)
    states = dict.fromkeys(keys.LAYERS, state)
    target = SimpleNamespace(_indexed=SimpleNamespace(layer_states=states), key_ws=ws)
    img = np.zeros((8, 64, 8), dtype=np.int64)
    img[:, :, 4:6] = pos
    img[4:, :, 5] = 53
    img[4:, :, 7] = 1
    planes = []
    for i in range(8):
        off = 29*MIB+i*6*527360*4
        x = ws[off:off+6*pad*4].view(torch.int32).reshape(6, pad).fill_(888)
        x[2:4].fill_(100 if i < 4 else -1)
        if i >= 4:
            x[2, 32:40] = x[2, 48:56] = 7
            x[3, 40:48] = x[3, 56] = 3
        planes.append(x)
    return target, img, p, ids, masks, packed, planes


class KeyAudit(unittest.TestCase):
    def snapshot(self, target, img, keep=6):
        result = dict(rows=owned_rows(302, 1))
        keys._snapshot(target, img, (np.array([keep << 32, 0], dtype=np.int64), None, np.zeros(1)), result, True)
        return result

    def test_layout_version_and_tp8(self):
        for abi in (302, 312):
            self.assertEqual([owned_rows(abi, r).start for r in range(8)], [0, 2, 4, 0, 2, 4, 0, 2])
        for abi in (202, 212):
            self.assertEqual(owned_rows(abi, 2), range(6))
        for abi in (102, 301, 311, 999):
            with self.assertRaises(ValueError):
                owned_rows(abi, 1)

    def test_read_owned_planes_and_all_logical_keys(self):
        target, img, _, _, _, packed, planes = image()
        original = self.snapshot(target, img)
        self.assertEqual(original["gathered"], 25)
        self.assertEqual(len(original["scores"]), 8)
        np.testing.assert_array_equal(original["scores"][0][0], [*range(8), *range(1016, 1024)])
        np.testing.assert_array_equal(original["scores"][1][0], [*range(560, 568), 1024])
        for x in planes:
            x[4:].fill_(10)
        packed[1].fill_(22)
        after = self.snapshot(target, img)
        original["track"] = after["track"] = []
        planes[-1][3, 56] = 88
        bad = self.snapshot(target, img)
        bad["track"] = []
        with patch.object(keys, "reduce_max", side_effect=lambda x: x):
            self.assertEqual(keys.compare_shadow(original, after), ([0]*12, 100))
            self.assertEqual(keys.compare_shadow(original, bad)[0][8], 1)
        planes[-1][3, 56] = -1
        with self.assertRaisesRegex(ValueError, "validity"):
            self.snapshot(target, img)

    def test_reject_stale_cursor_padding_mask_ids_and_key_bytes(self):
        target, img, header, ids, masks, packed, _ = image()
        for a, i in ((header, 514), (header, 505), (ids, 5), (masks, (2, 0)),
                     (masks, (2, 4)), (packed, (4, 0, 0))):
            old = a[i].item()
            a[i] = old+1
            with self.assertRaises(ValueError):
                self.snapshot(target, img)
            a[i] = old

    def test_verifier_undo_only_affects_uncommitted_rows(self):
        target, img, _, _, _, packed, _ = image()
        packed[7, 0].fill_(17)
        with self.assertRaisesRegex(ValueError, "committed"):
            self.snapshot(target, img)
        snap = self.snapshot(target, img, keep=3)
        self.assertEqual((snap["gathered"], snap["rolled"], snap["restored"]), (24, 1, 1))
        self.assertEqual(snap["scores"][-1][0][-1], 1024)

    def test_multiple_stripes_and_high_ids(self):
        pos = 526842
        rows = owned_rows(312, 2)
        count = (pos + 13)//8
        mask = np.zeros((2, count), np.int32)
        mask[0, [0, 64, 65536, count-1]] = 1
        mask[1, [1, 65537, count-1]] = 1
        ids, flags = [], []
        header = np.zeros(515, np.int32)
        groups = (count-2)//64
        for lane in range(64):
            lo = groups*lane//64*64
            end = count if lane == 63 else groups*(lane+1)//64*64
            live = [j for j in range(lo, end) if mask[0, j] or mask[1, j]]
            pad = -len(live)%8
            header[8*lane:8*lane+2] = [len(live)+pad, len(live)]
            ids.extend([0]*pad + live)
            flags.extend([[0, 0]]*pad + [mask[:, j] for j in live])
        header[512:515] = [pos+(len(ids)-count)*8, len(ids), pos]
        slots = check_layout(pos, rows, mask, header, np.array(ids), np.array(flags).T)
        np.testing.assert_array_equal(np.array(ids)[slots], np.flatnonzero(mask.any(0)))

    def test_gate_and_inactive_pair(self):
        from benchmarks.ds41_key_audit import _paths
        opt = SimpleNamespace(position=132096, history_position=263168)
        paths = [[0]*8, [0]*4+[1]*4, [2]*4+[1]*4]
        track = [(np.array([p, 0], dtype=np.int64), None, None) for p in (132095, 132096, 263168)]
        trace = dict(paths=paths, track=track)
        self.assertTrue(_paths(trace, "group", opt))
        self.assertFalse(_paths(trace, "shared", opt))
        paths[0][-1] = 1
        self.assertFalse(_paths(trace, "group", opt))

    def test_prefill_probe_does_not_leave_a_hook_or_accept_a_noop(self):
        from benchmarks import ds41_key_audit as audit
        from types import ModuleType
        source = ModuleType("engine")
        source.backbone = SimpleNamespace(candidate_scores=lambda q: None)
        class Attention:
            def _select(self):
                if getattr(self, "candidate_prefill", False):
                    for _ in range(8):
                        source.backbone.candidate_scores(torch.zeros((1, 16)))
                return torch.zeros((1, 128, 512), dtype=torch.int32)
        layers = [SimpleNamespace(attn=Attention()) for _ in range(40)]
        def prepare(suffix):
            for li in keys.LAYERS[4:]:
                layers[li].attn._select()
        s = SimpleNamespace(engine=SimpleNamespace(model=SimpleNamespace(layers=layers)), prepare=prepare)
        with patch.dict("sys.modules", engine=source), patch.object(audit, "reduce_max", side_effect=lambda x: x):
            self.assertTrue(audit.audit_prefill(s, 131072, [0]*128, lambda *a, **k: None))
            self.assertTrue(all(not vars(layers[i].attn) for i in keys.LAYERS[4:]))
            s.prepare = lambda suffix: None
            with self.assertRaisesRegex(ValueError, "missing sparse"):
                audit.audit_prefill(s, 131072, [0]*128, lambda *a, **k: None)
            self.assertTrue(all(not vars(layers[i].attn) for i in keys.LAYERS[4:]))


class RecordedKeys(unittest.TestCase):
    data = Path(__file__).resolve().parents[1] / "benchmarks/data/keys30"

    def test_rollback_and_missing_diagnostics_rejected(self):
        from benchmarks.ds41_main29_report import audit
        with gzip.open(self.data/"current.jsonl.gz", "rt") as stream:
            rows = list(map(json.loads, stream))
        audit(rows)
        crossing, = [r for r in rows if r.get("crossing")]
        self.assertEqual((crossing["kept"], crossing["rolled"], crossing["restored"]), (1, 22, 22))
        for field in ("kept", "rolled", "restored"):
            with patch.dict(crossing, {field: 23}), self.assertRaises(ValueError):
                audit(rows)
        with self.assertRaises(ValueError):
            audit([r for r in rows if not r.get("crossing")])
        with self.assertRaises(ValueError):
            audit([r for r in rows if r.get("event") != "sparse_probe"])

    def test_same_inputs_and_acceptance(self):
        from benchmarks.ds41_main29_report import report
        pair = report([self.data/(name+".jsonl.gz") for name in ("previous", "current")])
        result = pair["comparisons"]["current.jsonl.gz"]
        self.assertEqual(len(result["cases"]), 6)
        self.assertTrue(all(x["same_rounds"] for x in result["cases"].values()))
        self.assertEqual(set(result["probes"]), {93,119})
        self.assertTrue(all(x["first_difference"] is None for x in result["probes"].values()))
        for name, expected in (("previous", 29), ("current", 11)):
            cases = pair["runs"][name+".jsonl.gz"]["cases"]
            for length, case in cases.items():
                q = case["key_audit"]
                self.assertEqual(q["workspace_bytes"], expected << 20)
                if length >= 65536 and name == "current":
                    self.assertEqual((q["prefill"]["tile_rows"], q["prefill"]["products"]), (16, 32))
