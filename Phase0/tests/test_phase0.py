import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from phase0 import max_matches,f1_for_subset,pose_select,support_score,masks_from_label,best_pairs

class Tests(unittest.TestCase):
    def test_matching(self):
        a=np.array([[.9,.8],[.85,.1],[.1,.9]])
        self.assertEqual(max_matches(a,.5),2)
        self.assertEqual(max_matches(np.zeros((2,2)),.5),0)
    def test_f1_ceiling(self):
        a=np.array([[.9,.0],[.0,.8],[.0,.1]])
        self.assertAlmostEqual(f1_for_subset(a,[0,1],2),1.)
        self.assertAlmostEqual(f1_for_subset(a,[0,2],2),.5)
        self.assertAlmostEqual(f1_for_subset(a,[0,1,2],2),.8)
    def test_pose(self):
        x=np.zeros((20,30),bool);x[5:15,5:10]=1
        p={'points':[(0.,0.),(7.,8.),(7.,12.),None], 'tags':['visible','visible','visible','missing']}
        self.assertAlmostEqual(support_score(x,p)[0],1.)
        # Excludes entry point and missing tip
        p['points'][0]=(-100.,-100.)
        self.assertAlmostEqual(support_score(x,p)[0],1.)
    def test_pose_selector(self):
        m=np.zeros((2,20,30),bool)
        m[0,5:15,5:10]=1;m[1,5:15,20:25]=1
        poses=[{'points':[None,(22.,8.),(22.,12.),None], 'tags':['missing','visible','visible','missing']}]
        chosen=pose_select(m,np.array([.9,.6]),poses,k=1)
        self.assertEqual(chosen,[1])
    def test_colors(self):
        l=np.array([[0,3,3],[0,9,9]])
        ids, masks=masks_from_label(l)
        self.assertEqual(ids,[3,9]);self.assertEqual(len(masks),2)

if __name__=='__main__':unittest.main()
