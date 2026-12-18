"""Small offline checks for the automatic labeling viewer (no GPU or operator data)."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import viser

from graspgenx_training.auto import AutoPanel
from graspgenx_training.auto_view import FILTERS, glyphs, image_for
from graspgenx_training.batch import select_frames, task_path, totals


class AutoTest(unittest.TestCase):
    def test_frame_range_and_explicit_selection(self):
        names = ['frame_0001','frame_0003','frame_0004']
        self.assertEqual(select_frames(names,names[1],names[2],''),names[1:])
        self.assertEqual(select_frames(names,names[0],names[2],
                                      'frame_0004，frame_0001 frame_0004'),names[::2])
        for start,end,subset in [(2,0,''),(0,1,'frame_0002')]:
            with self.assertRaises(ValueError):
                select_frames(names,names[start],names[end],subset)

    def test_never_reuse_existing_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = task_path(root,'新批次_01')
            job.mkdir()
            for name in ['新批次_01','..','/tmp/somewhere','nested/path','']:
                with self.assertRaises(ValueError):
                    task_path(root,name)

    def test_images_and_poses(self):
        points = np.tile(np.eye(4),(2,1,1))
        points[1,:3,3] = [.3,.4,.5]
        lines = glyphs(points,[.091,.025,.070],.2).reshape(2,4,2,3)
        np.testing.assert_allclose(lines[1]-lines[0],np.broadcast_to(points[1,:3,3],(4,2,3)),atol=1e-7)
        rgb = np.full((2,3,3),50,np.uint8)
        mask = np.array([[0,0,255],[0,0,255]],np.uint8)
        self.assertEqual(image_for(rgb,mask,'掩码')[0,2,0],255)
        self.assertTrue((image_for(rgb,mask,'分割叠加')[0,2]!=50).any())
        self.assertTrue((rgb==50).all())

    def test_viewer_uses_only_saved_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'test'
            for src in ('clouds','auto'):
                (folder/src).mkdir(parents=True)
            key = 'frame_0001'
            poses = np.tile(np.eye(4),(4,1,1))
            reason = ['review','collision','ik_pre','ik_grasp']
            np.savez(folder/'auto'/f'{key}.npz',poses=poses,tcp=poses,reason=reason,
                     clearance=[.004,.001,.006,.007],ik=[[1,1],[-1,-1],[0,-1],[1,0]],
                     scores=[.9,.8,.7,.6])
            np.savez(folder/'clouds'/f'{key}.npz',xyz=np.ones((10,3),'f'),rgb=np.zeros((10,3),'uint8'),
                     mask=np.zeros((12,12),'uint8'),image=np.zeros((12,12,3),'uint8'))
            np.savez(folder/'mesh.npz',vertices=np.eye(3),faces=np.array([[0,1,2]]))
            labels = '{"frame_0001/0":"yes"}'
            (folder/'manual.json').write_text(labels)
            job = dict(ik_stages=['pre','grasp'],frames=[key,'frame_0002'],bags=tmp,
                       results={key:dict(stats={'input_points':10},counts=dict.fromkeys(reason,1)),
                                'frame_0002':dict(error='分割失败')},
                       yolo={'confidence':.5},generator={'samples':4},
                       workflow={'collision':{'threshold_m':.002,'num_samples':2000},
                                 'ik':{'retreat_m':.08,'num_seeds':32}},
                       gripper={'sweep_volume':{'extents':[.091,.025,.07]}})
            (folder/'task.json').write_text(json.dumps(job))
            self.assertEqual(sum(totals(job).values()),4)
            server = viser.ViserServer(host='127.0.0.1',port=18085,verbose=False)
            try:
                panel = AutoPanel(server,root=root)
                view = panel.results
                self.assertEqual(len(view.ids),4)
                self.assertIn('已审核 1 / 1',view.stats.content)
                for idx,scope in enumerate(FILTERS[1:-1]):
                    view.scope.value = scope
                    view.filter()
                    self.assertEqual(view.ids.tolist(),[idx])
                view.mesh.value = True
                view.draw()
                self.assertTrue(view.tool.visible)
                panel.show_frame('frame_0002')
                self.assertFalse(view.tool.visible)
                self.assertIsNone(view.cloud)
                self.assertFalse(view.handles)
                panel.navigate('上一帧')
                self.assertEqual(view.frame.value,key)
                panel.close()
                self.assertEqual((folder/'manual.json').read_text(),labels)
            finally:
                server.stop()
