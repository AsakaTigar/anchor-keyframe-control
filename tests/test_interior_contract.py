import unittest
import numpy as np
from anchor.interior_contract import symmetric_design, interior_slot, relocate_condition

class ContractTests(unittest.TestCase):
    def test_exact_signed_probe(self):
        v,p,m=symmetric_design(30,24)
        np.testing.assert_allclose((p-m)/.2,v)
        np.testing.assert_allclose((p+m)/2,.5)
        self.assertEqual(v.shape,(30,24))
        self.assertTrue(np.all((m>=0)&(p<=1)))
    def test_boundary_center_rejected(self):
        with self.assertRaises(ValueError): symmetric_design(30,24,center=1.)
    def test_move_not_copy(self):
        x=np.zeros((2,13,4,2,2),dtype=np.float32)
        x[:,0]=np.arange(16).reshape(4,2,2)+1
        y=relocate_condition(x,24,49,4)
        self.assertEqual(interior_slot(24,49,4),(6,13))
        np.testing.assert_array_equal(y[:,6],x[:,0])
        self.assertEqual(np.count_nonzero(y[:,:6]),0)
        self.assertEqual(np.count_nonzero(y[:,7:]),0)
        self.assertGreater(np.count_nonzero(x[:,0]),0)
    def test_unexpected_layout_fails_closed(self):
        x=np.zeros((1,13,2,2,2)); x[:,1]=1
        with self.assertRaises(ValueError): relocate_condition(x,24,49,4)
        with self.assertRaises(ValueError): interior_slot(23,49,4)
        with self.assertRaises(ValueError): interior_slot(0,49,4)
    def test_wrong_length_fails_closed(self):
        with self.assertRaises(ValueError): relocate_condition(np.zeros((1,14,2,2,2)),24,49,4)

if __name__=="__main__": unittest.main()
