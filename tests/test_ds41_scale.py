import unittest
from types import SimpleNamespace as NS

import numpy as np

from hybridinfer.experiments.ds41_batch_clock import summarize
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import _batch_kernel, index_modes
from hybridinfer.experiments.ds41_scale import arms, milestones
from hybridinfer.experiments.ds41_scale_probe import inputs, errors


class ScalingTests(unittest.TestCase):
    def test_kernel_selection(self):
        lib = NS()
        e = NS(target_moe=NS(lib=lib),normal_attn=NS(lib=lib))
        self.assertEqual(_batch_kernel(e,"adaptive","stock"),"both")
        with self.assertRaisesRegex(ValueError,"paired"):
            _batch_kernel(e,"adaptive","wire")
        lib.project_ffn_tp8_dual = object()
        self.assertEqual(_batch_kernel(e,"adaptive","wire"),"wire")
        with self.assertRaisesRegex(ValueError,"attention"):
            _batch_kernel(e,"adaptive","flow_wire")
        lib.ag_run_normal_overlap = object()
        self.assertEqual(_batch_kernel(e,"adaptive","flow_wire"),"flow_wire")
        for f,k in (("adaptive","other"),("adaptive","dual"),("none","flow"),("both","dual"),("adaptive",[])):
            with self.assertRaises(ValueError):
                _batch_kernel(e,f,k)

    def test_select_boundary(self):
        ns = [6144, 16384, 32768, 65536, 131072, 262144, 524288, 524289]
        for candidate in ("v17","v18","v19"):
            self.assertEqual(index_modes(ns, candidate, 131072),
                             ("v13","v13","tp8","v11",candidate,candidate,candidate,"v11"))
        self.assertEqual(index_modes(ns), ("v13","v13","tp8","v11","v11","v11","v11","v11"))

    def test_clock_calibration(self):
        ticks = np.arange(85)*1000
        ticks[:2] = [1800,1900]
        stamps = np.broadcast_to(ticks[None,:,None],(1,85,4))
        inner = np.broadcast_to(np.arange(1,9)*100,(1,2,40,2,8))
        r = summarize(stamps,inner,82.2)
        self.assertAlmostEqual(r["clock_mhz"],1000)
        self.assertAlmostEqual(r["marker_us"],.1)
        self.assertAlmostEqual(r["normal"],31*.9)
        self.assertAlmostEqual(r["indexed"],8*.9)
        self.assertAlmostEqual(r["total"],82*.9)
        self.assertAlmostEqual(r["normal_publish"],6.2)
        self.assertAlmostEqual(r["moe_finish"],8.)
        with self.assertRaises(RuntimeError):
            summarize(stamps[:,::-1],inner,82.2)

    def test_timing_includes_first_anchor_and_lagging_row(self):
        self.assertEqual(arms(1),arms(2)[::-1])
        pk = np.zeros((3,2,10),np.int64)
        pk.view("<i4")[:,:,1] = [[5,2],[2,2],[4,3]]
        marks,ms = milestones(pk,[1.,2.],[6.,8.,11.],8)
        self.assertEqual(marks,[[6.,6.,6.,8.],[6.,8.,11.,11.]])
        self.assertEqual(ms,[1.,9/7])
        with self.assertRaises(RuntimeError):
            milestones(pk,[1.,2.],[6.,8.,11.],9)

    def test_layer_probe(self):
        a,b = inputs(41,2)
        self.assertTrue(a[0][0].equal(a[0][2]))
        self.assertFalse(a[0].equal(b[0]))
        self.assertEqual(errors(a[1].numpy(),a[1].numpy()),[0.,0.,0.])
        self.assertAlmostEqual(errors(np.ones(4),np.array([1.,0.,0.,1.]))[2],.5**.5)
