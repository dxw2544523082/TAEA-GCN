"""Phase 1. Leave upstream code intact. All temporal operations precede layout mixing."""
import types

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pilot_bandattn import build_model

MODELS = {
    'M0': '原始 AT-DGNN',
    'M1': '绝对度归一化基线',
    'M2': '普通因果卷积对照',
    'M3': '指数膨胀因果卷积',
    'M4': '对称膨胀卷积对照',
    'M5': '按电极与时间自适应融合',
    'M6': '因果膨胀与自适应融合',
    'M7': '等权融合对照',
    'M8': '并行多尺度膨胀卷积',
}


def signed_norm(layer, x):
    a = layer.compute_similarity(x)
    a = a + torch.eye(a.size(-1), device=x.device, dtype=x.dtype)
    # Self loop and Gram diagonal imply sum(abs(A_i)) >= 1 for finite input.
    d = torch.diag_embed(a.abs().sum(-1).rsqrt())
    return torch.bmm(torch.bmm(d, a), d)


class Temporal(nn.Module):
    """Shared over electrodes. Strictly left-padded except in the centered control."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.rates = [1]*6 if kind == 'M2' else [1, 2, 4, 8, 16, 32]
        self.stem = nn.Conv2d(1, 4, 1)
        self.blocks = nn.ModuleList(nn.Conv2d(4, 4, (1, 3), dilation=(1, d))
                                    for d in self.rates)
        self.readout = nn.Conv2d(4, 1, 1, bias=False)

    def forward(self, x):
        start = h = self.stem(x)
        for op, d in zip(self.blocks, self.rates):
            left = d if self.kind == 'M4' else 2*d
            z = start if self.kind == 'M8' else h
            h = h + 0.5 * F.silu(op(F.pad(z, (left, 2*d-left, 0, 0))))
        return x + 0.1 * self.readout(h)


class Fusion(nn.Module):
    """On MEEG, align centers of pooled valid convolutions by fractional steps."""
    def __init__(self, adaptive):
        super().__init__()
        self.gate = (nn.Sequential(nn.Conv2d(3, 8, 1), nn.SiLU(), nn.Conv2d(8, 3, 1))
                     if adaptive else None)

    def forward(self, branches):
        # Last-axis centers = (k-1)/2 + 7.5 + 4*t. Offsets 0, 6.25, 9.375.
        n = branches[0].shape[-1]
        rows = [z.mean(1, keepdim=True) for z in branches]
        assert [z.size(-1) for z in rows] == [172,184,191]
        aligned = torch.cat([
            (1-r)*z[..., i:i+n] + r*z[..., i+1:i+n+1] if r else z[..., :n]
            for z,i,r in zip(rows, [0,6,9], [0,.25,.375])], dim=1)
        w = self.gate(aligned).softmax(1) if self.gate is not None else 1/3
        shared = (w*aligned).sum(1,keepdim=True)
        # Map fused context back to the native grids. Keep non-overlap unchanged.
        result = []
        for x,i,r in zip(branches, [0,6,9], [0,.25,.375]):
            y = shared if not r else (1-r)*shared[...,1:]+r*shared[...,:-1]
            offset = i + int(r>0)
            v = x[..., offset:offset+y.size(-1)]
            correction = y - v.mean(1,keepdim=True)
            result.append(x + .2*F.pad(correction,(offset,x.size(-1)-offset-y.size(-1))))
        return torch.cat(result,dim=-1)


class Candidate(nn.Module):
    def __init__(self, name, protocol, graph):
        super().__init__()
        if name not in MODELS:
            raise ValueError(name)
        self.core = build_model('AT-DGNN', protocol, graph)
        if name != 'M0':
            for layer in self.core.dynamic_gcn.layers:
                layer.normalize_adjacency_matrix = types.MethodType(signed_norm,layer)
        if name in ('M2','M3','M4','M6','M8'):
            self.temporal = Temporal('M3' if name=='M6' else name)
        else:
            self.temporal = nn.Identity()
        if name in ('M5','M6','M7'):
            # An identical random starting point for the M5 and M6 gates.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+8000)
                self.fusion = Fusion(name!='M7')
        else:
            self.fusion = None

    def forward(self, x):
        m = self.core
        x = self.temporal(x)
        if self.fusion is None:
            return m(x)
        z = self.fusion([op(x) for op in (m.Tception1,m.Tception2,m.Tception3)])
        z = m.sliding_window_processor(m.feature_integrator(z))
        z = m.local_filter_fun(z, m.local_filter_weight)
        z = m.bn(m.aggregate.forward(z))
        return m.fc(m.bn_(m.dynamic_gcn(z)).flatten(1))
