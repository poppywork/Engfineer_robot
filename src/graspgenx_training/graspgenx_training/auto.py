"""Viser control panel for offline automatic grasp labeling."""
import copy
from datetime import datetime
from html import escape
import os
from pathlib import Path
import subprocess
import threading
import time
import traceback

import viser

from .auto_view import NO_TASK, Results, badges
from .batch import Batch, bag_names, list_tasks, prepare_options, read_job, select_frames, totals
from .cli import DATA, ROOT, read, share


def suggested_name():
    return datetime.now().strftime('batch_%Y%m%d_%H%M%S')


class AutoPanel:
    def __init__(self, server, task=None, root=DATA):
        self.server, self.root = server, root
        self.lock = threading.RLock()
        self.batch, self.done = None, 0
        self.cfg = read(share('graspgenx_training')/'config/workflow.yaml')
        self.names = []
        self.directory = None
        gui = server.gui
        gui.configure_theme(control_layout='fixed',control_width='large',dark_mode=True,
                            show_logo=False,show_share_button=False,brand_color=(34,184,162))
        server.scene.world_axes.visible = False
        server.scene.set_up_direction('-y')
        gui.add_html('<div style="font-size:20px;font-weight:650;margin:3px 0">'
                     '自动打标　<span style="color:#57dac2;font-size:13px">GraspGenX</span></div>')
        self.status = gui.add_html('')
        self.progress = gui.add_progress_bar(0.,visible=False,color='teal')
        tabs = gui.add_tab_group()
        self.results = r = Results(server,tabs,root)
        with tabs.add_tab('新建任务',viser.Icon.PLUS):
            self.name = gui.add_text('任务名称',suggested_name())
            source = root/'zero_pose_bags'
            if not source.is_dir():
                source = ROOT/'data/rosbags'
            self.bags = gui.add_text('Bag 目录',str(source))
            self.scan_button = gui.add_button('扫描目录',icon=viser.Icon.REFRESH,color='gray')
            self.first = gui.add_dropdown('起始帧',['—'])
            self.last = gui.add_dropdown('结束帧',['—'])
            self.subset = gui.add_text('指定帧','',hint='可填 frame_0015,frame_0058，留空使用上面的范围')
            self.selection = gui.add_html('')
            defaults = read(share('grasp_generation')/'config/node.yaml')['grasp_generation']['ros__parameters']
            yolo = read(share('yolo')/'config/inference.yaml')['realtime_inference']['ros__parameters']
            self.conf = gui.add_slider('分割阈值',.05,1.,.01,yolo['confidence'])
            self.samples = gui.add_number('每帧候选数',defaults['samples'],min=1,max=2000,step=1)
            self.distance = gui.add_number('碰撞阈值 mm',self.cfg['collision']['threshold_m']*1000,
                                           min=.1,max=50.,step=.1)
            with gui.add_folder('碰撞、两点 IK 与外参',expand_by_default=False):
                self.surface = gui.add_number('表面采样数',self.cfg['collision']['num_samples'],
                                              min=1,max=50000,step=100)
                ik = self.cfg['ik']
                self.seeds = gui.add_number('IK 种子数',ik['num_seeds'],min=1,max=128,step=1)
                self.position = gui.add_number('位置容差 mm',ik['position_tolerance_m']*1000,
                                               min=.1,max=50.,step=.1)
                self.angle = gui.add_number('姿态容差 rad',ik['orientation_tolerance_rad'],
                                            min=.001,max=.5,step=.001)
                self.transforms = gui.add_text('外参文件','',hint='逐帧 T_base_camera YAML 绝对路径')
                self.groups = gui.add_text('分组文件','',hint='同场景帧的分组 YAML 绝对路径')
                gui.add_markdown('外参留空时匹配已补齐的零位采集记录。预抓取沿接近轴后退 8 cm。')
            self.follow = gui.add_checkbox('回看页跟随最新结果',True)
            self.start_button = gui.add_button('开始自动打标',color='teal',icon=viser.Icon.PLAYER_PLAY)
            self.stop_button = gui.add_button('停止当前任务',color='red',icon=viser.Icon.PLAYER_STOP,disabled=True)
            self.run_info = gui.add_html('仅创建新任务。已有筛选结果和人工标签不会被覆盖。')
        self.inputs = [self.name,self.bags,self.scan_button,self.first,self.last,self.subset,
                       self.samples,self.conf,self.distance,self.surface,self.seeds,self.position,
                       self.angle,self.transforms,self.groups,self.start_button]
        self.bind(r.task,lambda:self.show_task(r.task.value))
        self.bind(r.frame,lambda:self.show_frame(r.frame.value))
        self.bind(r.nav,lambda:self.navigate(r.nav.value),click=True)
        self.bind(r.scope,r.filter)
        self.bind(r.mode,r.paint_image)
        self.bind(r.view,lambda:[r.camera(c,r.view.value) for c in server.get_clients().values()],click=True)
        for item in (r.rank,r.mesh,r.solo,r.scale,r.opacity):
            self.bind(item,r.draw)
        for item in (r.shade,r.size):
            self.bind(item,r.paint_cloud)
        for item in (self.first,self.last,self.subset,self.bags):
            self.bind(item,self.describe)
        self.bind(self.scan_button,self.scan,click=True)
        self.bind(self.start_button,self.start,click=True)
        self.bind(self.stop_button,self.stop,click=True)
        self.scan()
        self.refresh(task)
        if task and r.task.value!=task:
            self.notice('未找到指定的两点任务，已加载可用结果',True)

    def bind(self, handle, fn, click=False):
        def callback(event):
            if event.client is None:
                return
            try:
                with self.lock,self.server.atomic():
                    fn()
            except Exception as exc:
                self.notice(str(exc),True)
                traceback.print_exc()
        (handle.on_click if click else handle.on_update)(callback)

    def notice(self, text, error=False):
        shade = '#ff8891' if error else '#abc4cf'
        self.status.content = f'<div style="color:{shade};font-size:13px">{escape(text)}</div>'

    def refresh(self, preferred=None):
        r = self.results
        names = list_tasks(self.root)
        r.task.options = names or [NO_TASK]
        if names:
            self.show_task(preferred if preferred in names else names[0])
        else:
            self.notice('请在新建任务页选择 Bag 目录')

    def show_task(self, name):
        if name == NO_TASK:
            return
        r = self.results
        job = read_job(self.root/name)
        key = r.frame.value if r.folder == self.root/name else None
        r.open(name,job,key)
        if not self.batch:
            n = len(job['results'])
            text = '完成' if n==len(job['frames']) else '部分结果'
            self.notice(f'{text}　{n} / {len(job["frames"])} 帧　·　{totals(job)["review"]:,} 个候选通过筛选')

    def show_frame(self, key):
        r = self.results
        if r.job and key in r.job['results']:
            r.open(r.folder.name,r.job,key)

    def navigate(self, action):
        r = self.results
        if action == '刷新任务':
            self.refresh(r.task.value)
        elif r.job:
            keys = list(r.job['results'])
            pos = keys.index(r.frame.value) + (1 if action=='下一帧' else -1)
            self.show_frame(keys[pos%len(keys)])

    def scan(self):
        self.directory = Path(self.bags.value.strip()).expanduser().resolve()
        self.names = bag_names(self.directory) if self.bags.value.strip() else []
        self.first.options = self.last.options = self.names or ['—']
        self.first.value,self.last.value = (self.names[0],self.names[-1]) if self.names else ('—','—')
        self.subset.value = ''
        self.describe()

    def selected(self):
        if self.directory != Path(self.bags.value.strip()).expanduser().resolve():
            raise ValueError('目录有变化，请重新扫描')
        return select_frames(self.names,self.first.value,self.last.value,self.subset.value)

    def describe(self):
        try:
            keys = self.selected()
            note = '指定列表优先' if self.subset.value.strip() else '可在指定帧中填入逗号分隔的帧名'
            self.selection.content = f'<b>选中 {len(keys)} / {len(self.names)} 帧</b>　{note}'
        except ValueError as exc:
            self.selection.content = '<span style="color:#ff9b8e">'+escape(str(exc))+'</span>'

    def busy(self, value):
        for item in self.inputs:
            item.disabled = value
        self.stop_button.disabled = not value
        self.progress.visible = value

    def start(self):
        if self.batch is not None:
            return
        keys = self.selected()
        folder, options = prepare_options(
            self.root,self.name.value.strip(),self.directory,keys,self.transforms.value,
            self.groups.value,int(self.samples.value),float(self.conf.value))
        cfg = copy.deepcopy(self.cfg)
        cfg['collision'].update(num_samples=int(self.surface.value),threshold_m=self.distance.value/1000.)
        cfg['ik'].update(num_seeds=int(self.seeds.value),position_tolerance_m=self.position.value/1000.,
                         orientation_tolerance_rad=self.angle.value)
        self.batch = Batch(folder,options,cfg,len(keys))
        self.done = 0
        self.progress.value = 0.
        self.busy(True)
        self.run_info.content = f'任务 <b>{escape(folder.name)}</b> 正在初始化'
        self.notice('正在加载模型')

    def stop(self):
        if self.batch:
            self.batch.stop()
            self.stop_button.disabled = True
            self.notice('正在停止，已完成的帧将保留')

    def tick(self):
        with self.lock,self.server.atomic():
            batch = self.batch
            if batch is None:
                return
            code = batch.proc.poll()
            if batch.stop_at is not None and code is None:
                if time.monotonic()-batch.stop_at < 5:
                    return
                batch.close()
                code = batch.proc.returncode
            job,stage,percent = batch.progress()
            n = len(job['results']) if job else 0
            if n and n != self.done:
                self.done = n
                r = self.results
                if batch.folder.name not in r.task.options:
                    r.task.options = list_tasks(self.root)
                if self.follow.value or r.folder is None:
                    key = next(reversed(job['results']))
                    try:
                        r.open(batch.folder.name,job,key)
                    except Exception as exc:
                        self.follow.value = False
                        self.notice(f'预览失败，自动打标继续运行　{exc}',True)
                        traceback.print_exc()
                        return
                elif r.folder == batch.folder:
                    r.job = job
                    r.frame.options = list(job['results'])
                    r.update_stats()
            counts = totals(job) if job else {}
            self.run_info.content = (f'<b>{escape(batch.folder.name)}</b>　{n} 帧完成'
                                     + (badges(counts) if counts else ''))
            self.progress.value = percent
            if code is None:
                self.notice(stage)
                return
            try:
                if batch.stop_at is not None:
                    message = f'已停止　保留 {n} 帧筛选记录'
                elif code:
                    message = '任务失败　'+batch.error()
                else:
                    message = f'已完成 {n} 帧　·　{counts["review"]:,} 个候选通过筛选'
                self.notice(message,bool(code and batch.stop_at is None))
                if n:
                    self.name.value = suggested_name()
            finally:
                batch.close()
                self.batch = None
                self.busy(False)

    def close(self):
        with self.lock:
            if self.batch:
                self.batch.close()
                self.batch = None


def serve(task,port,window):
    server = viser.ViserServer(host='127.0.0.1',port=port,label='GraspGenX · 自动打标')
    panel = viewer = None
    try:
        panel = AutoPanel(server,task)
        url = f'http://127.0.0.1:{server.get_port()}/'
        print('自动打标地址',url)
        if window:
            python = Path.home()/'.local/share/xanylabeling-env/bin/python'
            viewer = subprocess.Popen([str(python),'-Bsu','-m','graspgenx_training.window',url,'自动打标'],
                                      env={k:v for k,v in os.environ.items() if not k.startswith('QT_')})
        while viewer is None or viewer.poll() is None:
            time.sleep(.4)
            panel.tick()
        if viewer.returncode:
            raise RuntimeError('桌面窗口启动失败，可去掉 --window 使用浏览器')
    except KeyboardInterrupt:
        pass
    finally:
        if panel:
            panel.close()
        if viewer and viewer.poll() is None:
            viewer.terminate()
        server.stop()
