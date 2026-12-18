"""Fine-tune the actual GraspGenX discriminator, leaving the generator untouched."""
from datetime import datetime
from pathlib import Path
import random
import shutil

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from .cli import save
from .dataset import export
from .lora import (inject_lora, merge_lora_modules, parameter_counts,
                   prepare_lora_training, adapter_state_dict)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(db, part, maximum, seed):
    result = []
    rng = np.random.default_rng(seed)
    for group in db[part].values():
        xyz = group['points'][...]
        if len(xyz) > maximum:
            xyz = xyz[rng.choice(len(xyz), maximum, replace=False)]
        result.append((torch.from_numpy(xyz[None]), torch.from_numpy(group['poses'][...]),
                       torch.from_numpy(db['condition'][...][None]),
                       torch.from_numpy(group['labels'][...])))
    return result


def predict(model, batch):
    points, poses, cond, labels = [x.cuda() for x in batch]
    data = dict(points=points, grasps=[poses], sweep_volume_open_and_mid=cond)
    logits = model(data)[0]['logits'].reshape(-1)
    if logits.shape != labels.shape or not torch.isfinite(logits).all():
        raise ValueError('判别器分数异常')
    return logits, labels


@torch.no_grad()
def evaluate(model, data, seed):
    model.eval()
    seed_all(seed)
    outputs, targets = zip(*(predict(model,batch) for batch in data))
    logits, labels = torch.cat(outputs), torch.cat(targets)
    loss = F.binary_cross_entropy_with_logits(logits,labels,reduction='none')
    balanced = .5*(loss[labels==1].mean()+loss[labels==0].mean())
    top = [float(y[x.argmax()]) for x,y in zip(outputs,targets) if y.any()]
    return dict(val_bce=float(balanced), top1=float(np.mean(top)))


def train(folder, job, epochs=None, check_only=False):
    if job.get('capture',{}).get('transform_source') == 'urdf_estimate':
        print('离线模拟训练数据：采集关节为用户确认零位，外参为 URDF 估算。')
    cfg = job['workflow']['training']
    seed = job['workflow']['seed']
    epochs = cfg['epochs'] if epochs is None else epochs
    if epochs < 1 or cfg['max_points'] < 64 or cfg['patience'] < 1:
        raise ValueError('请检查训练参数')
    out = folder/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    path = export(folder,job,out)
    print('数据集',path)
    if check_only:
        return out
    from graspgenx.models.discriminator import GraspGenDiscriminator
    from omegaconf import OmegaConf
    with h5py.File(path,'r') as db:
        training, validation = [batches(db,part,cfg['max_points'],seed) for part in ('train','val')]
    seed_all(seed)
    cp = Path(job['dis_path'])
    config = cp.parent/'config.yaml'
    def build():
        return GraspGenDiscriminator.from_config(OmegaConf.load(config).discriminator).cuda()
    model = build()
    model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model'],strict=True)
    targets = inject_lora(model,r'object_encoder\.enc\.enc[34]\.block\d+\.attn\.(qkv|proj)',
                          rank=cfg['rank'],alpha=cfg['alpha'],dropout=cfg['dropout'])
    prepare_lora_training(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'])
    labels = torch.cat([batch[-1] for batch in training]).cuda()
    weights = len(labels)/(2*torch.bincount(labels.long()).float())
    print('LoRA',len(targets),parameter_counts(model))
    best, best_epoch, history = float('inf'), 0, []
    for epoch in range(1,epochs+1):
        seed_all(seed+epoch)
        model.train()
        for layer in model.modules():
            if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()
        losses = []
        for i in np.random.permutation(len(training)):
            optimizer.zero_grad(set_to_none=True)
            x,y = predict(model,training[i])
            loss = F.binary_cross_entropy_with_logits(x,y,weight=weights[y.long()])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        metrics = dict(epoch=epoch,train_bce=float(np.mean(losses)),**evaluate(model,validation,seed))
        history.append(metrics)
        print(metrics)
        save(out/'metrics.json', history)
        if metrics['val_bce'] < best:
            best, best_epoch = metrics['val_bce'], epoch
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch >= cfg['patience']:
            break
    model.load_state_dict(state,strict=True)
    model.eval()
    torch.save(adapter_state_dict(model),out/'lora_adapter.pt')
    merge_lora_modules(model)
    stage = out/'pending'
    stage.mkdir()
    shutil.copyfile(config,stage/'config.yaml')
    path = stage/f'epoch_{best_epoch}.pth'
    torch.save(dict(model=model.state_dict(),epoch=best_epoch),path)
    reloaded = build().eval()
    reloaded.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True)
    with torch.no_grad():
        seed_all(seed)
        expected = predict(model,validation[0])[0]
        seed_all(seed)
        actual = predict(reloaded,validation[0])[0]
        torch.testing.assert_close(expected,actual,rtol=1e-5,atol=1e-6)
    save(out/'summary.json',dict(best_epoch=best_epoch,val_bce=best,reload_verified=True,
                                 checkpoint=str(cp),targets=targets,
                                 transform_source=job.get('capture',{}).get('transform_source','legacy'),
                                 ik_stages=job.get('ik_stages',['pre','grasp','lift'])))
    (out/'gen').symlink_to(Path(job['gen_path']).parent,target_is_directory=True)
    stage.rename(out/'dis')
    print('权重重载核验通过',out/'dis'/path.name)
    return out
