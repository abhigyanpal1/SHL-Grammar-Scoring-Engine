import unittest
import pandas as pd
import numpy as np
from reproduce import reproduce

class RefinementTest(unittest.TestCase):
    def test_alignment_and_scaling(self):
        base = pd.DataFrame({'filename':['a.wav','b.wav'],'label':[3.,4.]})
        audit = pd.DataFrame({'filename':['b.wav','a.wav'],'champion_02929':[4.,3.],'candidate':[3.99,3.02]})
        np.testing.assert_allclose(reproduce(base,audit).label,[3.296,3.852])
    def test_mismatched_ids(self):
        with self.assertRaises(ValueError):
            reproduce(pd.DataFrame({'filename':['a'],'label':[3]}),pd.DataFrame({'filename':['b']}))
