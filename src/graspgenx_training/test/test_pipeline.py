import tempfile
import unittest
from unittest.mock import Mock
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from graspgenx_training.cli import ASSET, share, read
from graspgenx_training.capture import zero_chain, resolve_frames
from motion_planning.planner import pregrasp
from graspgenx_training.dataset import Review, collect, split, export
from graspgenx_training.screen import Arm, gripper_mesh, rigid, screen, rank_candidates


class Geometry(unittest.TestCase):
    def setUp(self):
        self.g = read(ASSET/'config.json')
        self.cfg = read(share('graspgenx_training')/'config/workflow.yaml')
        self.job = dict(workflow=self.cfg)

    def test_open_mesh(self):
        mesh = gripper_mesh(ASSET,self.g)
        visual = trimesh.load_mesh(ASSET/'vis_mesh.obj',process=False)
        for a,b in ((mesh,visual),(visual,mesh)):
            self.assertLess(cKDTree(a.vertices).query(b.vertices)[0].max(),1.e-5)

    def test_collision_first_and_two_endpoints(self):
        samples = np.zeros((20,3))
        raw = np.tile(np.eye(4),(4,1,1))
        raw[:,0,3] = np.arange(4)*.12
        raw[:,:3,:3] = [[0,0,1],[1,0,0],[0,1,0]]
        # Only the first pose collides. All four gripping volumes are empty.
        points = np.zeros((6,3))
        base = np.eye(4)
        base[:3,:3] = [[0,-1,0],[1,0,0],[0,0,1]]
        base[:3,3] = [.1,.2,.3]
        arm = Mock()
        arm.solve.side_effect = [np.array([False,True,True]), np.array([False,True])]
        r = screen(points,raw,self.g,self.job,samples,base,arm)
        self.assertEqual(arm.solve.call_count,2)
        np.testing.assert_array_equal(r['reason'],['collision','ik_pre','ik_grasp','review'])
        np.testing.assert_array_equal(r['ik'],[[-1,-1],[0,-1],[1,0],[1,1]])
        goals = base @ r['tcp']
        np.testing.assert_allclose(r['grasp_base'],goals)
        np.testing.assert_allclose(r['pre_base'],[pregrasp(g,.08) for g in goals])
        np.testing.assert_allclose(arm.solve.call_args_list[0].args[0],r['pre_base'][1:])
        np.testing.assert_allclose(arm.solve.call_args_list[1].args[0],goals[2:])
        np.testing.assert_allclose((goals-r['pre_base'])[:,:3,3],np.tile([0,.08,0],(4,1)),atol=1e-10)

    def test_rank_and_validate(self):
        raw = np.tile(np.eye(4),(3,1,1))
        raw[:,0,3] = [2,4,6]
        ordered, scores = rank_candidates(raw,[.1,.9,.9])
        np.testing.assert_array_equal(ordered[:,0,3],[4,6,2])
        np.testing.assert_array_equal(scores,[.9,.9,.1])
        raw[0,0,0] = -1
        with self.assertRaises(ValueError):
            rank_candidates(raw,[.1,.2,.3])
        with self.assertRaises(ValueError):
            rigid(np.zeros((4,4)))

    def test_zero_pose(self):
        names,edges,base,digest = zero_chain(share('rm_description'))
        self.assertEqual(names,[f'joint_{i}' for i in range(1,7)])
        self.assertEqual(len(edges),8)
        self.assertEqual(len(digest),64)
        np.testing.assert_allclose(base[:3,3],[-.029774295,-.057652228,.324668124],atol=1e-7)
        np.testing.assert_allclose(base[:3,:3].T @ base[:3,:3],np.eye(3),atol=1e-8)

    def test_capture_matching(self):
        with tempfile.TemporaryDirectory() as tmp:
            bags = Path(tmp)
            (bags/'f').mkdir()
            (bags/'f/metadata.yaml').write_text(
                'rosbag2_bagfile_information: {starting_time: {nanoseconds_since_epoch: 123}}')
            with self.assertRaises(ValueError):
                resolve_frames(bags,['f'],None,bags)
            data = dict(stamp_ns={'f':124},T_base_camera=np.eye(4).tolist())
            (bags/'capture.json').write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                resolve_frames(bags,['f'],None,bags)
            data['stamp_ns']['f'] = 123
            (bags/'capture.json').write_text(json.dumps(data))
            transforms,_ = resolve_frames(bags,['f'],None,bags)
            np.testing.assert_allclose(transforms['f'],np.eye(4))

    def test_fk_ik(self):
        arm = Arm(share('motion_planning')/'config',self.g)
        goal = arm.forward(np.array([[0.,1.,-1.,0.,.2,0.]]))[0][0]
        far = goal.copy()
        far[0,3] = 5.
        ok = arm.solve(np.stack([goal,far]),self.cfg['ik'],np.random.default_rng(42))
        np.testing.assert_array_equal(ok,[True,False])
        p = goal.copy()
        p[:3,3] -= p[:3,:3] @ self.g['fingertip']
        result = screen(np.tile(goal[:3,3],(5,1)),[p],self.g,self.job,
                        np.zeros((20,3)),np.eye(4),arm)
        np.testing.assert_array_equal(result['ik'],[[1,1]])


class Data(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        (self.path/'auto').mkdir()
        (self.path/'clouds').mkdir()
        self.job = dict(ik_stages=['pre','grasp'],capture={'transform_source':'urdf_estimate'},
                        results={},groups={},gripper=read(ASSET/'config.json'),
                        workflow=read(share('graspgenx_training')/'config/workflow.yaml'))
        for i in range(4):
            key = f'f{i}'
            self.job['results'][key] = {}
            self.job['groups'][key] = str(i//2)
            np.savez(self.path/'auto'/f'{key}.npz',reason=['review']*4+['collision'],ik=[[1,1]]*4+[[-1,-1]],
                     poses=np.tile(np.eye(4),(5,1,1)))
            np.savez(self.path/'clouds'/f'{key}.npz',xyz=np.random.default_rng(i).random((80,3)))
        self.r = Review(self.path,self.job)

    def test_no_unchecked_reviews(self):
        np.savez(self.path/'auto/f0.npz',reason=['review'],ik=[[-1,-1]])
        with self.assertRaises(ValueError):
            Review(self.path,self.job)

    def test_review(self):
        with self.assertRaises(ValueError):
            collect(self.path,self.job)
        self.r.decide(0,'yes')
        self.assertEqual(Review(self.path,self.job).pending(),1)
        self.r.decide(0,'no')
        self.assertEqual(self.r.undo(),0)
        self.assertEqual(Review(self.path,self.job).labels[self.r.ids[0]],'yes')
        self.r.undo()
        self.assertEqual(Review(self.path,self.job).pending(),0)

    def test_splits_and_labels(self):
        for i in range(0,16,4):
            for j,label in enumerate(['yes','no','unsure']):
                self.r.decide(i+j,label)
        scenes = collect(self.path,self.job)
        for data in scenes.values():
            self.assertEqual(sorted(data['sources']),['collision','no','yes'])
            np.testing.assert_allclose(data['points'].mean(0),0,atol=1e-6)
            np.testing.assert_allclose(data['poses'][0,:3,3],-data['center'])
        sets = split(scenes,.2,42)
        self.assertEqual(len(sets['val']),2)
        self.assertEqual(len({scenes[k]['group'] for k in sets['train']}),1)
        path = export(self.path,self.job,self.path/'test')
        with h5py.File(path) as db:
            self.assertEqual(db['condition'].shape,(12,))
            self.assertEqual(db.attrs['ik_stages'],'pre,grasp')
            self.assertEqual(db.attrs['transform_source'],'urdf_estimate')
            self.assertFalse(set(db['train']) & set(db['val']))
            self.assertEqual(set(db['scenes']),set(db['train'])|set(db['val']))
            for key in db['train']:
                self.assertEqual(db['train'][key].id,db['scenes'][key].id)
                self.assertEqual(db['train'][key]['ik'].shape,(3,2))
            self.assertEqual(db['train'][sets['train'][0]]['labels'][...].sum(),1)
        with self.assertRaises(ValueError):
            split({'f0':scenes['f0'],'f1':scenes['f1']},.2,42)


if __name__ == '__main__':
    unittest.main()
