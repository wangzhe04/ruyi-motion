"""Geometric falsifiers for the triangle detector. Synthetic distances are metres."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

import motion_hand_cross as cross


LEFT = np.array([[-.012,0,-.012],[.012,0,-.012],[0.,0,.012]])
RIGHT = np.array([[-.009,-.01,0],[.009,-.01,0],[0,.01,0]])
HAND = cross.Patch(np.array([[0,1,2]]), ("LeftHandThumb3",)*3)
OTHER = cross.Patch(np.array([[0,1,2]]), ("RightHandIndex2",)*3)
PAIR = (cross.PAIRS[0],)


class Scene:
    def __init__(self, path, gap=0., pair=PAIR[0], scale=1., yaw=0., common=0.):
        self.path, self.pair, self.gap, self.scale = path, pair, gap, scale
        self.rotation = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
        self.common = common

    def sample(self, times, parts):
        t = np.asarray(times)
        carry = np.stack((t*self.common,t*0.,t*0.),axis=1)[:,None]
        delta = np.stack((self.path(t),t*0.+self.gap,t*0.),axis=1)[:,None]
        return {self.pair[0]: (LEFT+carry)@self.rotation.T*self.scale,
                self.pair[1]: (RIGHT+carry+delta)@self.rotation.T*self.scale}


def report(scene, n=3, cap=16, stop=False, first=0):
    return cross.scan(scene,first,n,scene.scale,{scene.pair[0]:HAND,scene.pair[1]:OTHER},
                      (scene.pair,),depth=False,max_substeps=cap,stop=stop)


class CheckCut(unittest.TestCase):
    def test_touch_and_gap_are_not_intersections(self):
        for p,q in ((LEFT,LEFT), (LEFT,RIGHT+[.0105,0.,0.]), (LEFT,RIGHT+[0.,.01,0.]),
                    (LEFT,RIGHT+[0.,.010001,0.]), (LEFT,RIGHT+[0.,-.01,0.]),
                    (LEFT,RIGHT+[0.,0.,.012]), (LEFT,np.zeros_like(RIGHT))):
            self.assertIsNone(cross.crossing(p,HAND,q,OTHER))
            self.assertIsNone(cross.crossing(q,OTHER,p,HAND))

    def test_thin_and_reversed_winding_preserve_the_cut(self):
        for width in (.0,.009,.01049):
            for end in (RIGHT,RIGHT[::-1]):
                contact=cross.crossing(LEFT,HAND,end+[width,0,0],OTHER)
                self.assertIsNotNone(contact)
                self.assertEqual(contact["bone"], "LeftHandThumb3")
                self.assertAlmostEqual(contact["point"][1],0.)

    def test_one_center_and_hold_separated_by_clear_samples(self):
        observed=report(Scene(lambda t:np.where(((t>=2)&(t<=4))|(t==7),0.,.04)),n=9,cap=2)
        self.assertEqual([(r['firstFrame'],r['lastFrame'],r['sampledHits'])for r in observed['events']],[(2,4,5),(7,7,1)])

    def test_half_frame_invisible_on_integral_positions(self):
        rows=report(Scene(lambda t:(t-.5)*.07),n=2,cap=2)
        hit,=rows['events']
        self.assertEqual((hit['frame'],hit['wholeFrames'],hit['sampledHits']),(.5,0,1))

    def test_fast_crossing_and_plane_graze_with_clear_integral_and_half_samples(self):
        fast=lambda t:(t-.25)*.18
        self.assertEqual(report(Scene(fast),n=2,cap=2)['events'],[])
        row=report(Scene(fast),n=2)
        self.assertGreater(row['extraSamples'],0)
        hit,=row['events']
        self.assertLessEqual(hit['firstFrame'],.25)
        self.assertGreaterEqual(hit['lastFrame'],.25)
        self.assertEqual(report(Scene(fast,gap=.01005),n=2)['events'],[])
        self.assertEqual(report(Scene(fast,gap=.01),n=2)['events'],[])

    def test_insufficient_budget_is_explicit(self):
        scene=Scene(lambda t:(t-.28125)*.8)
        data=report(scene,n=2)
        self.assertTrue(data['cappedHalfIntervals'])
        self.assertEqual(data['events'],[])
        self.assertTrue(report(scene,n=2,stop=True)['unresolved'])
        self.assertTrue(report(scene,n=2,cap=32)['events'])

    def test_disjoint_hands_and_opposite_arm(self):
        for pair in cross.PAIRS:
            apart=Scene(lambda t:.1+t*.05,pair=pair)
            self.assertEqual(report(apart)['narrowPairs'],0)
            hit=report(Scene(lambda t:t*0.,pair=pair),stop=True)
            self.assertEqual((hit['joint'],hit['other']),pair)

    def test_shared_rigid_travel_is_not_relative_speed(self):
        moved=report(Scene(lambda t:t*0.,common=2.1,scale=.71,yaw=71.))
        self.assertEqual(moved['extraSamples'],0)
        self.assertEqual(moved['events'][0]['wholeFrames'],3)

    def test_long_holds_are_not_split_at_the_batch_boundary(self):
        row=report(Scene(lambda t:t*0.),n=49,first=1)
        self.assertEqual(row['samples'],95)
        self.assertEqual(len(row['events']),1)
        self.assertEqual(row['events'][0]['sampledHits'],95)

    def test_another_digit_can_be_deeper_than_the_first_cut(self):
        source=[]
        surface=[]
        for depth,x in ((.001,0.),(.006,.15)):
            source.extend([[x,-depth,0.],[x+.008,.01,0.],[x-.008,.01,0.]])
            surface.extend([[x-.06,0.,-.05],[x,0.,.05],[x+.06,0.,-.05]])
        faces=np.arange(6).reshape(2,3)
        fingers=cross.Patch(faces,("Thumb",)*3+("Pinky",)*3)
        target=cross.Patch(faces,("Wrist",)*3+("Hand",)*3)
        seen=cross.crossing(np.array(source),fingers,np.array(surface),target,depth=True)
        self.assertEqual((seen["insideBone"],seen["surfaceBone"]),("Pinky","Hand"))
        self.assertAlmostEqual(seen["depthEstimateMetres"],.006)
        self.assertGreater(seen["point"][0],.1)

    def test_statistical_equivalence_to_original_triangle_witness_off_tangencies(self):
        from motion_body_touch import _pierces
        rng = np.random.default_rng(511)
        for _ in range(160):
            p,q=rng.normal(size=(2,1,3,3))*.07
            hit=_pierces(p,q) is not None or _pierces(q,p) is not None
            self.assertEqual(cross.crossing(p[0],HAND,q[0],OTHER) is not None,hit)

    def test_bad_samples_never_pass_as_clear(self):
        with self.assertRaises(ValueError):
            report(Scene(lambda t:t*np.nan))
        with self.assertRaises(ValueError):
            report(Scene(lambda t:t*0.),cap=17)


if __name__ == "__main__":
    unittest.main()
