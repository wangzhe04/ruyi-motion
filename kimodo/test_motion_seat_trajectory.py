"""Unit-level safety tests, with no role, title, answer or scene-specific switches."""
from types import SimpleNamespace
from unittest import TestCase,main
from unittest.mock import patch
from dataclasses import replace
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
import motion_seat_geometry as geo
import motion_seat_trajectory as path
import motion_seat_rays as ray
import motion_seat_review as review

def samples(size=1.):
    n=46
    solid=SimpleNamespace(name='board',kind='seat',shape='box',ghost=False,carrier=None,soft=.02*size,
        middle=np.array([.1,.44,-.1])*size,half=np.array([.24,.027,.25])*size,
        turned=Rotation.from_euler('y',63,degrees=True).as_matrix())
    local=np.array([0.,.47,0.])*size
    root=np.tile(local+[0.,.113*size,0.],(n,1))
    root[:12,1]+=.29*size
    root[12:21,1]+=np.linspace(.29,0,9)*size
    gaps=np.tile([-.078,-.077,-.075],(n,1))*size
    gaps[:14]+=.26*size
    gaps[14:21]+=np.array([.23,.18,.13,.083,.048,.016,0.])[:,None]*size
    hits=np.where(gaps[:,2]<=.018*size,20,0)
    both=['left-foot@ground','right-foot@ground']
    rows=[dict(frame=i,support=both+(['pelvis@board']if i>=21 else []),pelvis=dict(position=root[i].tolist()))
          for i in (0,12,21,32,45)]
    stage=SimpleNamespace(n=n,size=size,root=root,poses=rows,args=dict(poses=rows),placed=[solid],contacts=[],tracks={},sk=None)
    seat=geo.Seating(solid,.467*size,.054*size,12,21,17,20,size,hits,gaps,(21,32,45))
    return stage,seat

class Geometry(TestCase):
    def setUp(self):
        self.stage,self.seat=samples()
    def measure(self):
        with patch('motion_skin.can',return_value=True),patch.object(geo,'sample',return_value=(self.seat.hits,self.seat.gaps)):
            return geo.measure(self.stage)
    def test_oriented_seat(self):
        s,why=self.measure()
        self.assertIsNone(why)
        self.assertAlmostEqual(s.top,.467)
        self.assertEqual((s.first,s.touch,s.fixed,s.still),(12,17,21,20))
        self.assertIsNone(geo.eligible(self.stage,s))
    def test_rotated_axis(self):
        self.seat.solid.turned=Rotation.from_euler('z',90,degrees=True).as_matrix()
        s,why=self.measure()
        self.assertIsNone(why)
        self.assertAlmostEqual(s.thickness,.48)
    def test_backrest_moving_ghost_sloped_and_duplicate(self):
        original=self.seat.solid
        for attr,value,why in [('kind','back','ambiguousSeat'),('carrier','train','movingOrNonBox'),
              ('ghost',True,'ambiguousSeat'),('shape','capsule','movingOrNonBox'),
              ('turned',Rotation.from_euler('x',4,degrees=True).as_matrix(),'sloped')]:
            item=deepcopy(original);setattr(item,attr,value);self.stage.placed=[item]
            self.assertEqual(self.measure()[1],why)
        self.stage.placed=[original,original]
        self.assertEqual(self.measure()[1],'ambiguousSeat')
    def test_unsteady_or_multiple(self):
        self.stage.root[-3,1]+=.07
        self.assertEqual(self.measure()[1],'noQuietTail')
        self.stage.poses[-2]['support']=['left-foot','right-foot']
        self.assertEqual(self.measure()[1],'multipleSupports')
    def test_no_inference_over_missing_contact(self):
        self.seat.hits[29]=0
        self.assertEqual(self.measure()[1],'noContinuousSeat')
    def test_no_claim_of_support_from_positive_or_depth(self):
        d=np.array([[-.04,-.01,-.01],[-.015,.004,.006],[-.020,.003,.005]])
        self.assertEqual(review.bearing(d,.02).tolist(),[False,False,True])
    def test_explicit_or_moving_inputs(self):
        for key in ('draft','base','partners','ballistic','objects','surfaceFit'):
            self.stage.args[key]=True
            self.assertEqual(geo.eligible(self.stage,self.seat),'baseOrDynamic')
            self.stage.args.pop(key)
        self.stage.args['taskChecks']={'places':[dict(frame=24,joint='pelvis')]}
        self.assertEqual(geo.eligible(self.stage,self.seat),'explicitPelvisTarget')
        self.stage.args['taskChecks']={'bodyTouches':[dict(startFrame=24,endFrame=30,joint='right-hand')]}
        self.assertEqual(geo.eligible(self.stage,self.seat),'explicitHandTask')
    def test_hand_and_foot_relationship(self):
        self.stage.contacts=[dict(joint='left-hand',startFrame=20,endFrame=33)]
        self.assertEqual(geo.eligible(self.stage,self.seat),'anchoredHand')
        self.stage.contacts=[]
        self.stage.poses[-1]['support']=['left-foot','pelvis@board']
        self.assertEqual(geo.eligible(self.stage,self.seat),'uncertainStance')
    def test_no_rigid_or_missing_bottom(self):
        for state in (0.,self.seat.thickness):
            self.seat.solid.soft=state
            self.assertEqual(geo.eligible(self.stage,self.seat),'rigidOrNoBottomReserve')
    def test_pose_contact_phase(self):
        for scale in (.80,1.,1.20):
            stage,seat=samples(scale)
            origin=stage.root.copy()
            shift=path.vertical(stage,seat)
            self.assertIsNotNone(shift)
            np.testing.assert_array_equal(stage.root,origin)
            np.testing.assert_array_equal(shift[:seat.first+1],0.)
            np.testing.assert_array_equal(shift[:,::2],0.)
            self.assertTrue(np.isfinite(shift).all())
            self.assertTrue(np.all(shift[seat.still:,1]>.05*scale))
            self.assertLess(np.ptp(shift[seat.still:,1]),1.e-8)
            self.assertLess(shift[seat.touch,1]+seat.gaps[seat.touch,2],.018*scale)
    def test_refuse_impossible_third_vertex(self):
        self.seat.gaps[-1,2]=.001
        self.assertIsNone(path.vertical(self.stage,self.seat))
    def test_refuse_out_of_scope_lift(self):
        self.seat.gaps[24:]-=.20
        self.assertIsNone(path.vertical(self.stage,self.seat))
    def test_evidence_is_not_a_goal(self):
        stage,seat=samples()
        contact=seat.gaps.copy()
        contact[17:]=[[-.011,-.004,-.002]]
        offered=replace(seat,gaps=contact)
        with patch.object(geo,'measure',return_value=(offered,None)):
            self.assertIsNone(review.check_seat(stage,seat)[1])
        contact[19]=[-.023,-.010,-.005]
        with patch.object(geo,'measure',return_value=(offered,None)):
            self.assertEqual(review.check_seat(stage,seat)[1],'tooDeep')
        with patch.object(geo,'measure',return_value=(replace(offered,touch=18),None)):
            self.assertEqual(review.check_seat(stage,seat)[1],'nearPhaseChanged')
    def test_directed_ray_rotation_and_miss(self):
        tri=np.array([[[0.,.1,0.],[.4,.1,0.],[0.,.1,.5]]])
        point=np.array([[.08,.074,.10]])
        for angle in (0.,33.,115.,201.):
            turn=Rotation.from_euler('y',angle,degrees=True).as_matrix()
            self.assertAlmostEqual(ray.displacement(point@turn,tri@turn,np.array([0.,1.,0.])),.026)
        self.assertFalse(np.isfinite(ray.displacement(point+2,tri,np.array([0.,1.,0.]))))
    def test_veto_not_best_effort(self):
        flags=dict(newClips=[],newSurface=[],missed=[])
        measured=[10,0,30.]
        feet=dict(footLost=[],afterAir=0,footDeltaMM=.002,footLowMM=[-4.,-4.],comDeltaMM=1.,
                  before=[measured]*4,after=[measured]*4,projectedAtEachHeight=[[measured]*2,[measured]*2])
        audit=dict(hands=flags,half=deepcopy(flags),seatHalf=[-17.,-2.],feet=feet,before=dict(stops=[]),after=dict(stops=[]))
        self.assertEqual(review.veto(audit,self.seat),[])
        audit['half']['missed']=[[15,0,0]]
        audit['hands']['newSurface']=[[17,1]]
        feet['footDeltaMM']=3.
        audit['after']['stops']=[(17,22)]
        feet['projectedAtEachHeight'][1][1]=[10,1,-11.]
        self.assertEqual(set(review.veto(audit,self.seat)),{'handObstacleHands','lostCleanHalf','foot','newStop','dynamicCOM'})

class OnlyWhenFree(TestCase):
    def setUp(self):
        import motion_seat_hang as hang
        self.hang=hang
        self.old,self.seat=samples()
        self.old.local=np.broadcast_to(np.eye(3),(self.old.n,77,3,3)).copy()
        self.trial=self.old.local.copy()
        self.trial[:,12]=Rotation.from_euler('y',6,degrees=True).as_matrix()
    def stops(self,tracks,sk):
        return [(21,25)] if np.max(abs(tracks['local_rot_mats'][-1,12]-np.eye(3)))>1.e-5 else []
    def test_only_free_arms(self):
        with patch.object(self.hang.motion_readback,'stops',self.stops):
            (result,),names=self.hang.restore(self.old,self.seat,self.old.args,(self.trial,))
            self.assertIn('left',names)
            np.testing.assert_allclose(result[:self.seat.first],self.trial[:self.seat.first],atol=1.e-9)
            np.testing.assert_allclose(result[-1,12],np.eye(3),atol=1.e-9)
            self.old.poses[-1]['leftHand']={'position':[.2,.6,.1]}
            (result,),names=self.hang.restore(self.old,self.seat,self.old.args,(self.trial,))
            self.assertNotIn('left',names)
            np.testing.assert_array_equal(result,self.trial)
    def test_large_change_or_another_layer_is_skipped(self):
        with patch.object(self.hang.motion_readback,'stops',self.stops):
            (result,),names=self.hang.restore(self.old,self.seat,dict(self.old.args,layers={'phrasing':.5}),(self.trial,))
            self.assertFalse(names)
            self.trial[:,12]=Rotation.from_euler('y',14,degrees=True).as_matrix()
            (result,),names=self.hang.restore(self.old,self.seat,self.old.args,(self.trial,))
            self.assertFalse(names)
    def test_boundary_contact_is_not_moved(self):
        import motion_seat_hands as hands
        a=np.zeros((self.old.n,4),bool);a[[12,21],0]=True
        b=a.copy();b[21,0]=False
        direction=np.broadcast_to([0.,1.,0.],(self.old.n,3))
        with patch.object(hands,'state',return_value=b),patch.object(hands.hull,'pairs',return_value=np.array([.02])):
            move,why=hands.fit(self.old,self.old,self.seat,'left',original=a,direction=direction)
            self.assertIsNone(why)
            np.testing.assert_array_equal(move[:self.seat.first+1],0.)
            self.assertGreater(move[21,1],.02)
            b[12,0]=False
            self.assertEqual(hands.fit(self.old,self.old,self.seat,'left',original=a,direction=direction)[1],'boundaryHand')

if __name__=='__main__':main(verbosity=2)
