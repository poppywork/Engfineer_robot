"""Read-only inspection of per-frame clouds and GraspGenX screening decisions."""
from collections import Counter
from html import escape
import json
from shlex import quote
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .batch import totals
from .dataset import validate_screen

# The same colors identify each outcome in the viewport and the two summaries.
STAGES = {
    'review': ('筛选通过', (52,224,158)),
    'collision': ('夹爪碰撞', (255,99,112)),
    'ik_pre': ('预抓取失败', (255,172,70)),
    'ik_grasp': ('抓取失败', (183,136,255)),
}
FILTERS = ['全部候选'] + [v[0] for v in STAGES.values()] + ['仅点云']
NO_TASK = '暂无两点任务'


def color(code):
    return '#%02x%02x%02x' % STAGES[code][1]


def badges(counts):
    parts = []
    for key,(label,_) in STAGES.items():
        parts.append(f'<div style="text-align:center"><div style="font-size:18px;'
                     f'color:{color(key)};font-weight:650">{counts.get(key,0):,}</div>'
                     f'<div style="font-size:12px;color:#c8cdd4">{label}</div></div>')
    return ('<div style="display:flex;justify-content:space-around;background:#181b20;'
            'padding:8px 0;border-radius:6px">'+''.join(parts)+'</div>')


def image_for(rgb, mask, mode):
    if mode == '原图' or mask is None:
        return rgb
    selected = mask > 0
    if mode == '掩码':
        return np.repeat(selected[:,:,None],3,axis=2).astype('uint8')*255
    overlay = rgb.copy()
    overlay[selected] = .55*rgb[selected] + .45*np.array([50,229,171])
    return overlay


def original_rgb(folder):
    from .capture import read_messages
    from sensor_msgs.msg import Image
    from rclpy.serialization import deserialize_message
    for key,_,buf,_ in read_messages(folder):
        if key == '/camera/color/image_raw':
            im = deserialize_message(buf,Image)
            if im.encoding == 'bgr8' and im.step == im.width*3:
                return np.frombuffer(im.data,np.uint8).reshape(im.height,im.width,3)[:,:,::-1].copy()
    raise ValueError('找不到原始彩色图')


def load_frame(folder, job, key):
    info = job['results'][key]
    if 'error' in info:
        try:
            rgb = original_rgb(Path(job['bags'])/key)
        except Exception:
            rgb = None
        return dict(error=info['error'], image=rgb, mask=None)
    with np.load(folder/'clouds'/f'{key}.npz') as cloud, np.load(folder/'auto'/f'{key}.npz') as auto:
        validate_screen(auto,key)
        data = {k:cloud[k] for k in ('xyz','rgb','image','mask')}
        data.update({k:auto[k] for k in ('poses','tcp','scores','reason','clearance','ik')})
    return data


def glyphs(tcp, extents, scale):
    # Center each icon on the TCP. Only the optional mesh is full-size.
    x,_,z = np.array(extents)*.5
    wire = np.array([[[-x,0,z],[-x,0,-z]],[[x,0,z],[x,0,-z]],
                     [[-x,0,-z],[x,0,-z]],[[0,0,-z],[0,0,-z-.04]]])
    return (np.einsum('nij,abj->nabi',tcp[:,:3,:3],wire*scale)
            + tcp[:,None,None,:3,3]).reshape(-1,2,3).astype('f')


class Results:
    def __init__(self, server, tabs, root):
        self.server, self.root = server, root
        self.scene, gui = server.scene, server.gui
        self.data, self.job, self.folder = {}, None, None
        self.handles = []
        self.cloud = self.tool = None
        self.ids = np.array([],dtype=int)
        with tabs.add_tab('筛选回看'):
            self.task = gui.add_dropdown('结果任务',[NO_TASK])
            self.frame = gui.add_dropdown('数据帧',['—'])
            self.nav = gui.add_button_group('切换',['上一帧','下一帧','刷新任务'])
            self.overview = gui.add_html('暂无结果，请在新建任务页启动批处理。')
            self.legend = gui.add_html('')
            self.scope = gui.add_dropdown('显示范围',FILTERS)
            self.rank = gui.add_slider('组内序号',1,2,1,1)
            self.detail = gui.add_html('')
            self.mesh = gui.add_checkbox('显示所选夹爪实体',False)
            self.solo = gui.add_checkbox('只看选中位姿',False)
            self.view = gui.add_button_group('视角',['斜视','正面','侧面','全景'])
            self.mode = gui.add_dropdown('图像',['分割叠加','原图','掩码'])
            self.image = gui.add_image(np.zeros((6,8,3),'uint8'),format='jpeg',visible=False)
            with gui.add_folder('三维显示设置',expand_by_default=False):
                self.shade = gui.add_dropdown('点云配色',['深度渐变','相机原色'])
                self.size = gui.add_slider('点径 mm',.5,3.5,.1,1.5)
                self.scale = gui.add_slider('轮廓比例',.05,1.,.05,.2)
                self.opacity = gui.add_slider('实体不透明度',.1,1.,.05,.45)
                gui.add_markdown('轮廓按比例缩小，中心是实际 TCP。白箭头从预抓取点指向最终抓取点。')
        with tabs.add_tab('批次统计'):
            self.stats = gui.add_html('请先打开一个任务。')
            self.skipped = gui.add_markdown('')
            self.review = gui.add_text('人工审核命令','',disabled=True,multiline=True)
            gui.add_markdown('本页只查看自动筛选。人工审核中的接受、拒绝和不确定不会改变这些统计。')
        server.on_client_connect(self.camera)

    def camera(self, client, which='斜视'):
        if 'xyz' not in self.data:
            return
        xyz = self.data['xyz']
        focus = np.median(xyz,axis=0)
        extent = max(.16,float(np.ptp(xyz,axis=0).max()))
        if which == '全景':
            pts = np.vstack([xyz,self.data['tcp'][:,:3,3],self.data['poses'][:,:3,3]])
            focus = (pts.min(0)+pts.max(0))/2
            extent = max(.24,np.linalg.norm(np.ptp(pts,axis=0)))
        direction = np.array({'斜视':[.65,-.32,-1.],'正面':[0,0,-1.],
                              '侧面':[1.,-.12,-.05],'全景':[.8,-.4,-1.]}[which])
        with client.atomic():
            client.camera.near,client.camera.far = .001,20.
            client.camera.fov = np.deg2rad(43)
            client.camera.position = focus + 1.88*extent*direction/np.linalg.norm(direction)
            client.camera.look_at = focus
            client.camera.up_direction = np.array([0.,-1.,0.])

    def update_stats(self):
        job = self.job
        counts = totals(job)
        n = sum(counts.values())
        items = job['results']
        errors = {k:v['error'] for k,v in items.items() if 'error' in v}
        passed = counts['review']
        stages = [('生成候选',n),('碰撞检查通过',n-counts['collision']),
                  ('预抓取 IK 通过',passed+counts['ik_grasp']),('两点 IK 通过',passed)]
        bars = ''.join(f'<div style="margin-top:12px">{title}<b style="float:right">{value:,}</b>'
                       f'<div style="background:#42464b;border-radius:4px;margin-top:5px">'
                       f'<div style="height:6px;width:{100*value/max(1,n):.2f}%;background:#40cdb2;'
                       'border-radius:4px"></div></div></div>' for title,value in stages)
        manual = self.folder/'manual.json'
        progress = ''
        if manual.is_file():
            try:
                labels = Counter(json.loads(manual.read_text()).values())
                progress = (f'<p>已审核 {sum(labels.values())} / {passed}<br>'
                            f'接受 {labels["yes"]}　不合理 {labels["no"]}　不确定 {labels["unsure"]}</p>')
            except (OSError,ValueError,AttributeError):
                progress = '<p>人工审核进度读取失败</p>'
        cfg = job['workflow']
        src = ('零位采集 · 外参为 URDF 估算（离线模拟）'
               if job.get('capture',{}).get('transform_source')=='urdf_estimate' else '逐帧提供的相机外参')
        self.stats.content = (
            f'<h3>{escape(self.folder.name)}</h3>{src}<p>已处理 {len(items)} / {len(job["frames"])} 帧'
            f'　跳过 {len(errors)} 帧</p>{badges(counts)}{bars}'
            f'<p>筛选通过率　<b>{100*passed/max(n,1):.1f}%</b></p>{progress}'
            f'YOLO 阈值 {job["yolo"]["confidence"]:.2f}　每帧 {job["generator"]["samples"]} 个候选<br>'
            f'碰撞阈值 {1000*cfg["collision"]["threshold_m"]:g} mm　'
            f'表面采样 {cfg["collision"]["num_samples"]} 点<br>'
            f'IK 种子 {cfg["ik"]["num_seeds"]}　预抓取后退 8 cm')
        self.skipped.content = ('**跳过记录**  \n' + '  \n'.join(f'{k}　{v}' for k,v in errors.items())
                                if errors else '当前没有跳过的帧。')
        self.review.value = (f'ros2 run graspgenx_training workflow review {quote(self.folder.name)} --window'
                             if passed and len(items)==len(job['frames']) else '任务完成并有通过的候选后可审核')

    def open(self, name, job, key=None):
        folder = self.root/name
        keys = list(job['results'])
        if not keys:
            return
        if key not in keys:
            key = next((k for k in keys if 'error' not in job['results'][k]),keys[0])
        data = load_frame(folder,job,key)
        if folder != self.folder:
            with np.load(folder/'mesh.npz') as mesh:
                vertices, faces = mesh['vertices'].astype('f'),mesh['faces'].astype('uint32')
            if self.tool is not None:
                self.tool.remove()
            self.tool = self.scene.add_mesh_simple('/gripper',vertices,faces,color=(248,214,144),
                                                   side='double',opacity=self.opacity.value,visible=False)
            self.scope.value = FILTERS[0]
        self.folder,self.job,self.data = folder,job,data
        self.task.value = name
        self.frame.options = keys
        self.frame.value = key
        self.update_stats()
        self.paint_image()
        self.paint_cloud()
        if 'error' in data:
            self.overview.content = '本帧已跳过　'+escape(str(data['error']))
            self.legend.content = ''
        else:
            info = job['results'][key]
            source = '　·　模拟外参' if job.get('capture',{}).get('transform_source')=='urdf_estimate' else ''
            self.overview.content = (f'目标点　{info["stats"]["input_points"]:,} → <b>{len(data["xyz"]):,}</b>　·　'
                                     f'候选　<b>{len(data["tcp"])}</b>{source}')
            self.legend.content = badges(info['counts'])
        self.filter()
        for client in self.server.get_clients().values():
            self.camera(client)

    def paint_image(self):
        rgb = self.data.get('image')
        self.image.visible = rgb is not None
        if rgb is not None:
            image = image_for(rgb,self.data['mask'],self.mode.value)
            self.image.image = image[::2,::2].copy()

    def paint_cloud(self):
        if self.cloud is not None:
            self.cloud.remove()
            self.cloud = None
        if 'xyz' not in self.data:
            return
        xyz = self.data['xyz']
        colors = self.data['rgb']
        if self.shade.value == '深度渐变':
            z = xyz[:,2]
            near,far = np.percentile(z,[4,96])
            t = np.clip((z-near)/max(.001,far-near),0,1)[:,None]
            colors = ((1-t)*[195,242,255] + t*[53,105,215]).astype('uint8')
        self.cloud = self.scene.add_point_cloud('/target',xyz,colors,point_size=.001*self.size.value,
                                                point_shape='circle',precision='float32')

    def filter(self):
        choice = self.scope.value
        reasons = self.data.get('reason',np.array([],dtype='U12'))
        self.ids = np.arange(len(reasons))
        if choice == '仅点云':
            self.ids = self.ids[:0]
        elif choice != FILTERS[0]:
            code = list(STAGES)[FILTERS.index(choice)-1]
            self.ids = np.flatnonzero(reasons==code)
        self.rank.max = max(2,len(self.ids))
        self.rank.value = 1
        self.rank.disabled = len(self.ids)<2
        self.draw()

    def draw(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        if self.tool is not None:
            self.tool.visible = False
        d = self.data
        if not len(self.ids):
            self.detail.content = ('本帧没有分割结果，可切换数据帧。' if 'error' in d else
                                   '仅显示目标点云' if self.scope.value=='仅点云' else '当前分组没有候选')
            return
        index = min(max(0,int(self.rank.value)-1),len(self.ids)-1)
        i = self.ids[index]
        code = d['reason'][i]
        state = {1:'通过',0:'失败',-1:'未检查'}
        pre, final = [state[x] for x in d['ik'][i]]
        self.detail.content = (
            f'<b style="color:{color(code)}">{STAGES[code][0]}</b>　'
            f'排名 #{i+1}　·　评分 {d["scores"][i]:.4f}<br>'
            f'最近距离 {d["clearance"][i]*1000:.2f} mm　·　组内 {index+1} / {len(self.ids)}<br>'
            f'预抓取 {pre}　·　最终抓取 {final}')
        ext = self.job['gripper']['sweep_volume']['extents']
        other = self.ids[self.ids!=i]
        if not self.solo.value and len(other):
            rgb = np.array([STAGES[k][1] for k in d['reason'][other]],dtype='uint8')
            lines = glyphs(d['tcp'][other],ext,self.scale.value)
            self.handles.append(self.scene.add_line_segments(
                '/candidates',lines,np.repeat(rgb,8,axis=0).reshape(-1,2,3),
                thickness=1.45,thickness_units='screen'))
        center = d['tcp'][i]
        self.handles.append(self.scene.add_line_segments(
            '/selected',glyphs(center[None],ext,self.scale.value),STAGES[code][1],
            thickness=4.,thickness_units='screen'))
        start = center[:3,3] - self.job['workflow']['ik']['retreat_m']*center[:3,2]
        self.handles.append(self.scene.add_arrows(
            '/approach',np.array([[start,center[:3,3]]],dtype='f'),(255,255,255),
            shaft_radius=.0012, head_radius=.0034,head_length=.009))
        pose = d['poses'][i]
        self.tool.wxyz = Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]]
        self.tool.position = pose[:3,3]
        self.tool.opacity = self.opacity.value
        self.tool.visible = self.mesh.value
