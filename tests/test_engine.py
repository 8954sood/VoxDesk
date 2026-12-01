import unittest

import numpy as np
from voxdesk import engine


class TestRegistration(unittest.TestCase):
    def test_ref_limits(self):
        with self.assertRaises(ValueError): engine.score_reference(np.zeros(48000,np.float32))
        with self.assertRaises(ValueError): engine.score_reference(np.ones(48000,np.float32))
        v=np.float32(.12*np.sin(np.arange(16000*6)*2*np.pi*151/16000))
        score, sample=engine.score_reference(v)
        self.assertTrue(np.isfinite(score))
        self.assertEqual(sample.shape,(48000,))
