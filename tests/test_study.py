import unittest
import numpy as np
from scipy import sparse
from scipy.stats import norm
from membp.data import circuit_for, make_graph
from membp.native import Decoder, Policy
from membp.scalar import decode_one
from membp.report import paired_bounds
from membp.search import loss


class TestStudy(unittest.TestCase):
    def test_graph(self):
        config=dict(p=.003,basis="z",distance=5,rounds=5)
        circ=circuit_for(config)
        H,A,p,sel=make_graph(circ,"basis")
        self.assertEqual((circ.num_detectors,H.shape,H.nnz),(120,(72,301),566))
        H2,A2,p2,sel2=make_graph(circ,"joint")
        self.assertEqual(H2.shape[0],120)
        self.assertGreater(H2.shape[1],H.shape[1])
        self.assertEqual(len(np.unique(sel)),len(sel))
        self.assertTrue(np.all((p>0)&(p<.5)))
        self.assertTrue(A.any() and A2.any())

    def test_independent_oracle(self):
        rng=np.random.default_rng(31349)
        M,N=7,12
        H=(rng.random((M,N))<.29).astype(np.uint8)
        H[np.arange(M),np.arange(M)]=1
        H[np.arange(M),(np.arange(M)+1)%N]=1
        prior=rng.uniform(.015,.32,N); action=(rng.random(N)<.5).astype(np.uint8)
        x=rng.integers(0,2,size=(40,M),dtype=np.uint8)
        config=dict(max_iter=11,threads=2,llr_clip=20.,gamma_bounds=[-.95,.95])
        weights=(.11,-.17,.21,.6,-.13,.06,-.18,.21,.08)
        dec=Decoder(sparse.csr_matrix(H),prior,action,config)
        for p in (Policy("a","time",.28,-.16,.4),Policy("b","local4",.35,.04,.23,weights[:4]),
                  Policy("c","local9",.15,.02,.52,weights),Policy("d","local9_additive",.3,-.03,1.,weights)):
            out=dec.run(x,p)
            self.assertTrue(np.any(out[:,2]>=7))
            for i,s in enumerate(x):
                ref,bits,_=decode_one(H,prior,action,s,p,config)
                np.testing.assert_array_equal(ref,out[i])
                self.assertEqual(bool(ref[0]),np.array_equal((H@bits)%2,s))

    def test_loss_and_interval(self):
        a=np.array([[1,0,1],[1,0,4],[0,0,10],[0,1,10]])
        np.testing.assert_array_equal(loss(a,np.array([0,1,0,0])),[0,1,1,1])
        lo,hi,up=paired_bounds(0,0,1000)
        self.assertAlmostEqual(-lo,hi)
        self.assertAlmostEqual(up,norm.ppf(.95)**2/(1000+norm.ppf(.95)**2),places=7)
        l,h,_=paired_bounds(10,20,500)
        l2,h2,_=paired_bounds(20,10,500)
        self.assertAlmostEqual(l,-h2);self.assertAlmostEqual(h,-l2)


if __name__=="__main__": unittest.main()
