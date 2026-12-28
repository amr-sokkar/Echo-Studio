import unittest
from .learn import *

class Checks(unittest.TestCase):
    def test_isolated_scatterer(self):
        for r,v,u,w in [(2.1,0,.27,-.39),(4.5,-2.1,-.3,.2),(6.2,1.2,.61,-.4)]:
            p=r*np.array([[u,np.sqrt(1-u*u-w*w),w]])
            x,_=receive(echo(p,p/r*v,np.ones(1),np.zeros(1)))
            np.testing.assert_allclose(x[0,1:3],[u,w],atol=1e-5)
            self.assertLess(abs(x[0,0]-r),DR)
            self.assertLess(abs(x[0,3]-v),DV)
    def test_silence(self):
        d,_=receive(np.zeros((12,M,N),complex))
        self.assertFalse(d.any())
        self.assertFalse(len(events(np.eye(9)[[2,2,2]],np.array([True,False,True]))))
    def test_no_vertical_leak(self):
        x=readset('dev')[0][:1]
        raw=x.copy();raw[...,2]=.67
        for a,b in zip(inputs(x,'horizontal'),inputs(raw,'horizontal')):self.assertTrue(torch.equal(a,b))
        self.assertFalse(torch.equal(inputs(x,'full')[1],inputs(raw,'full')[1]))
    def test_causal(self):
        x=readset('dev')[0][:1]
        p,q=infer(x)
        a,b=infer(x[:,:45])
        np.testing.assert_allclose(p[:,:45],a,atol=1e-5)
        np.testing.assert_allclose(q[:,:45],b,atol=1e-5)
    def test_separation(self):
        ids=set()
        for key,n in zip(('train','dev','held'),(280,35,70)):
            scenes=json.loads((ROOT/(key+'.json')).read_text())
            self.assertEqual(n,len(scenes))
            for r in scenes:
                self.assertNotIn(r['seed'],ids);ids.add(r['seed'])
                self.assertEqual(key=='held',r['height'] in [1.55,1.95])
    def test_saved_predictions(self):
        z=np.load(ROOT/'predictions.npz')
        r=json.loads((ROOT/'metrics.json').read_text())
        for k,s in r['results'].items():
            err=np.sqrt(np.square(z[k].astype('d')-z['truth']).sum(-1)).mean()*100
            self.assertAlmostEqual(err,s['mean'],places=4)
if __name__=='__main__':unittest.main()
