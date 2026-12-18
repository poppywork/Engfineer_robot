"""Single-operator, loopback-only Viser review of automatically screened poses."""
import fcntl
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .dataset import Review


def serve(folder, job, port, window=False):
    import viser
    lock = (folder/'review.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError('此任务已有审核窗口，请使用原窗口')
    review = Review(folder,job)
    total = len(review.queue)
    if not total:
        raise ValueError('没有待审核候选，请查看 task.json 中的筛选原因')
    server = viser.ViserServer(host='127.0.0.1', port=port, label='GraspGenX · 人工复核')
    scene, gui = server.scene, server.gui
    gui.configure_theme(dark_mode=True,control_width='medium',show_logo=False,
                        show_share_button=False,brand_color=(35,176,159))
    scene.world_axes.visible = False
    scene.set_up_direction('-y')
    gui.add_markdown('## 抓取复核　·　'+folder.name)
    if job.get('capture',{}).get('transform_source') == 'urdf_estimate':
        gui.add_markdown('**离线模拟**　采集关节为用户确认零位，外参为 URDF 估算。')
    elif 'ik_stages' not in job:
        gui.add_markdown('**旧版任务**　保留原筛选记录。')
    summary = gui.add_markdown('')
    status = gui.add_markdown('')
    yes = gui.add_button('接受',color='teal')
    no = gui.add_button('不合理',color='red')
    unsure = gui.add_button('不确定 · 排除训练',color='gray')
    undo = gui.add_button('撤销上一次判断')
    skip = gui.add_button('下一个待审核')
    navigator = gui.add_slider('候选序号',1,max(2,total),1,1,disabled=total==1)
    frames = list(dict.fromkeys(k for k,_ in review.queue))
    frame = gui.add_dropdown('录制帧',frames)
    reset = gui.add_button('重置视角')
    visible = gui.add_checkbox('显示夹爪',True)
    opacity = gui.add_slider('夹爪不透明度',.1,1.,.05,.45)
    depth_color = gui.add_checkbox('点云深度着色',True)
    gui.add_markdown('每次判断自动保存。青色箭头由预抓取点指向金色夹持中心。')
    with np.load(folder/'mesh.npz') as geom:
        tool = scene.add_mesh_simple('/tool',geom['vertices'].astype('f'),geom['faces'].astype('uint32'),
                                     color=(255,180,53),opacity=opacity.value,side='double')
    tip = scene.add_icosphere('/tcp',radius=.0025,color=(255,210,65))
    arrow = scene.add_arrows('/approach',np.array([[[0,0,-.080],[0,0,0]]],dtype='f'),
                             (34,225,203),shaft_radius=.0016,head_radius=.004,head_length=.009)
    cache = {}
    guard = threading.RLock()
    current = review.pending() or 0
    labels = {'yes':'已接受','no':'不合理','unsure':'不确定',None:'待判断'}

    def view(client):
        if not cache:
            return
        center = cache['center']
        with client.atomic():
            client.camera.near = .001
            client.camera.far = 10.
            client.camera.fov = np.deg2rad(42)
            client.camera.position = center + np.array([.55,-.25,-1])*cache['extent']*1.65
            client.camera.look_at = center
            client.camera.up_direction = np.array([0.,-1.,0.])

    def colors():
        if not depth_color.value:
            return cache['rgb']
        depth = cache['xyz'][:,2]
        near, far = np.percentile(depth, [4,96])
        scale = np.clip((depth-near)/max(far-near,.001),0,1)[:,None]
        return ((1-scale)*[160,255,237] + scale*[48,123,232]).astype('uint8')

    def render(index):
        nonlocal current
        current = index
        key, i = review.queue[index]
        with server.atomic():
            if cache.get('name') != key:
                if cache:
                    cache['cloud'].remove()
                    cache['image'].remove()
                with np.load(folder/'clouds'/f'{key}.npz') as data:
                    xyz = data['xyz']
                    cache.update(xyz=xyz,rgb=data['rgb'])
                    cloud = scene.add_point_cloud('/object',xyz,colors(),point_size=.0015,
                                                  point_shape='circle',precision='float32')
                    image = gui.add_image(data['image'][::2,::2].copy(),label='原始彩色图',format='jpeg')
                with np.load(folder/'auto'/f'{key}.npz') as data:
                    cache.update(name=key,cloud=cloud,image=image,poses=data['poses'],tcp=data['tcp'],
                                 ik=data['ik'],center=np.median(xyz,axis=0),
                                 extent=max(.23,np.ptp(xyz,axis=0).max()))
                for client in server.get_clients().values():
                    view(client)
            p = cache['poses'][i]
            tool.position = p[:3,3]
            arrow.position = tip.position = cache['tcp'][i,:3,3]
            arrow.wxyz = tool.wxyz = Rotation.from_matrix(p[:3,:3]).as_quat()[[3,0,1,2]]
            done = len(review.labels)
            summary.content = (f'**{key}**　·　已审核 **{done} / {total}**  \n'
                               f'接受 {list(review.labels.values()).count("yes")}　'
                               f'不合理 {list(review.labels.values()).count("no")}　'
                               f'不确定 {list(review.labels.values()).count("unsure")}')
            state = labels[review.labels.get(review.ids[current])]
            checks = cache['ik'][i]
            if len(checks) == 2:
                ik = '两点 IK 通过 · 后退 8 cm 和抓取终点'
            else:
                ik = '旧版三点 IK 通过' if np.all(checks==1) else '旧版未检查可达性'
            status.content = f'**{state}**　·　{ik}' + ('  \n**本轮审核已完成**' if done==total else '')
            undo.disabled = not review.history
            skip.disabled = done==total
            navigator.value = current+1
            frame.value = key

    def on_button(event):
        with guard:
            if event.target is undo:
                if review.history:
                    render(review.undo())
                return
            if event.target is not skip:
                label = 'yes' if event.target is yes else 'no' if event.target is no else 'unsure'
                review.decide(current,label)
            next_id = review.pending(current+1)
            render(current if next_id is None else next_id)

    for button in (yes,no,unsure,undo,skip):
        button.on_click(on_button)

    @navigator.on_update
    def jump(event):
        with guard:
            if event.client is not None and navigator.value-1 != current:
                render(navigator.value-1)

    @frame.on_update
    def switch(event):
        with guard:
            if event.client is None or frame.value == review.queue[current][0]:
                return
            ids = [i for i,(key,_) in enumerate(review.queue) if key == frame.value]
            render(next((i for i in ids if review.ids[i] not in review.labels),ids[0]))

    @depth_color.on_update
    def recolor(event):
        with guard:
            cache['cloud'].colors = colors()

    @visible.on_update
    def show(event):
        tool.visible = visible.value

    @opacity.on_update
    def fade(event):
        tool.opacity = opacity.value

    @reset.on_click
    def recenter(event):
        view(event.client)

    render(current)
    server.on_client_connect(view)
    url = f'http://127.0.0.1:{server.get_port()}/'
    print('审核地址',url)
    try:
        if window:
            python = Path.home()/'.local/share/xanylabeling-env/bin/python'
            subprocess.run([str(python),'-Bsu','-m','graspgenx_training.window',url],
                           env={k:v for k,v in os.environ.items() if not k.startswith('QT_')},check=True)
        else:
            while True:
                time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        lock.close()
