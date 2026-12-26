"""M11: AT-DGNN with centre-aligned per-electrode temporal attention.

DEAP-A, Fro ordering (the 32 columns must already be in the project order).
The two replacement stages are the scale-to-time interface and the window
processor. Reuse identical copies of a *fresh* M1 stem and graph readout.
No global argparse, CLI, CUDA or checkpoint side effects in this module.
"""
from copy import deepcopy
import torch
from torch import nn
import torch.nn.functional as F

GROUPS = (2,2,2,2,1,2,2,3,4,5,2,3,1,1)
LENGTHS = (109,117,121)
KERNELS = (64,32,16)
WIDTH = 32
TOKENS = 36
WINSIZE = 16
STRIDE = 8


def window_plan(length, size, stride):
    """Include the right endpoint without introducing a gap."""
    if not (0 < stride <= size <= length):
        raise ValueError("Expected 0 < stride <= size <= length")
    starts = list(range(0, length - size + 1, stride))
    last = length - size
    if last != starts[-1]:
        starts.append(last)
    return tuple(starts)


def topology(groups=GROUPS, permutation=None):
    # Rows index brain areas. Columns follow the input order.
    if tuple(groups) != GROUPS:
        raise ValueError("Only the DEAP Fro 14-area order has been validated")
    perm = list(range(32)) if permutation is None else list(permutation)
    if sorted(perm) != list(range(32)):
        raise ValueError("Expected a permutation of electrodes 0..31")
    h = torch.zeros(14,32)
    j = 0
    for i,n in enumerate(groups):
        h[i,perm[j:j+n]] = 1.0/n
        j += n
    return h


class AlignedScaleFusion(nn.Module):
    """Align log-power grids, gate valid scales, then pool to 36 ordered bins."""
    def __init__(self, aligned=True, adaptive=True):
        super().__init__()
        # Each branch has a distinct filter bank. Projections do not assume
        # that the same filter index has the same meaning on different scales.
        self.project = nn.ModuleList([nn.Linear(64,32,bias=False) for _ in LENGTHS])
        self.gate = nn.Sequential(nn.Linear(3,8),nn.SiLU(),nn.Linear(8,3)) if adaptive else None
        self.starts = tuple((k-min(KERNELS))//8 for k in KERNELS) if aligned else (0,0,0)
        valid = torch.zeros(121,3,dtype=torch.bool)
        for j,(a,n) in enumerate(zip(self.starts,LENGTHS)):
            valid[a:a+n,j] = True
        self.register_buffer('valid',valid)
        edges = [121*j//TOKENS for j in range(TOKENS+1)]
        pool = torch.zeros(121,TOKENS)
        for j,(left,right) in enumerate(zip(edges,edges[1:])):
            pool[left:right,j] = 1/(right-left)
        self.register_buffer('pool',pool)

    def weights(self, branches):
        if len(branches)!=3 or any(tuple(z.shape[1:])!=(64,32,n)
                                      for z,n in zip(branches,LENGTHS)):
            raise ValueError("Expected three DEAP Tception branches, [B,64,32,109/117/121]")
        means = torch.stack([F.pad(z.mean(1),(a,121-a-n))
                             for z,n,a in zip(branches,LENGTHS,self.starts)],dim=-1)
        logits = self.gate(means) if self.gate is not None else torch.zeros_like(means)
        return logits.masked_fill(~self.valid, -torch.inf).softmax(-1)

    def forward(self, branches):
        w = self.weights(branches)                 # B,C,121,3
        out = None
        for j,(op,z,a,n) in enumerate(zip(self.project,branches,self.starts,LENGTHS)):
            # Apply per-grid gates before compression. Pooling and the shared
            # linear projection commute. This avoids a large padded 5-D tensor.
            weighted = z * w[:,:,a:a+n,j].unsqueeze(1)
            binned = weighted @ self.pool[a:a+n]  # B,F,C,36
            part = op(binned.permute(0,2,3,1))    # B,C,36,32
            out = part if out is None else out + part
        return out


class ElectrodeWindows(nn.Module):
    """Attention sees time tokens from one electrode at a time."""
    def __init__(self, normalized=True):
        super().__init__()
        self.starts = window_plan(TOKENS,WINSIZE,STRIDE)
        ix = torch.tensor([list(range(a,a+WINSIZE)) for a in self.starts])
        self.register_buffer('index',ix)
        count = torch.bincount(ix.flatten(),minlength=TOKENS)
        if int(count.min()) < 1:
            raise ValueError("Window gap")
        self.register_buffer('count',count)
        self.normalized = normalized
        self.norm1 = nn.LayerNorm((WINSIZE,WIDTH))
        self.attention = nn.MultiheadAttention(WIDTH,8,batch_first=True)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.conv = nn.Conv1d(WIDTH,WIDTH,3,padding=1)
        # BN across a flattened (B*C) would share electrode statistics.
        self.out_norm = nn.LayerNorm(WIDTH)

    def split(self,x):
        return x[:,:,self.index,:]   # B,C,4,16,32

    def merge(self,y):
        # Fixed sums and slices rather than CUDA atomic index_add.
        result = sum(F.pad(y[:,:,j],(0,0,a,TOKENS-WINSIZE-a))
                     for j,a in enumerate(self.starts))
        if self.normalized:
            return result / self.count.view(1,1,-1,1).to(y.dtype)
        # Ablation: retain relative multiplicity, match the global mean gain.
        return result * (TOKENS/(WINSIZE*len(self.starts)))

    def forward(self,x):
        chunks = self.split(x)
        v = self.norm1(chunks.reshape(-1,WINSIZE,WIDTH))
        z,_ = self.attention(v,v,v,need_weights=False)
        z = self.norm2(z+v)
        z = self.conv(z.transpose(1,2)).transpose(1,2)
        return self.merge(F.relu(self.out_norm(z)).reshape_as(chunks))


def paired_channel_mix():
    """Mix rows (j,j+8,j+16,j+24). Each block Q=J/2-I preserves the mean and Q^2=I."""
    i=torch.arange(32)
    return .5*(i[:,None]%8==i[None,:]%8).float()-torch.eye(32)


class ElectrodeTimeATDGNN(nn.Module):
    def __init__(self,m1,*,permutation=None,adaptive=True,aligned=True,normalized=True,mixed=False):
        super().__init__()
        c = m1.core
        # Reuse the M1 implementation but keep only parameters on the path.
        if tuple(c.idx)!=GROUPS or tuple(c.local_filter_weight.shape)!=(32,1152):
            raise ValueError("Expected the 128 Hz DEAP-A Fro model")
        if any(getattr(layer.normalize_adjacency_matrix,'__name__','')!='signed_norm'
               for layer in c.dynamic_gcn.layers):
            raise ValueError("Pass an absolute-degree M1, not the original M0")
        blocks=(c.Tception1,c.Tception2,c.Tception3)
        if tuple(op[0].kernel_size[-1] for op in blocks)!=KERNELS:
            raise ValueError("Expected the original 64/32/16 sample kernels")
        self.stem = nn.ModuleList([deepcopy(op) for op in blocks])
        self.scales = AlignedScaleFusion(aligned,adaptive)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed()+1000)
            self.windows = ElectrodeWindows(normalized)
        self.local_filter_weight = deepcopy(c.local_filter_weight)
        self.local_filter_bias = deepcopy(c.local_filter_bias)
        self.register_buffer('group_map',topology(c.idx,permutation))
        self.register_buffer('mix',paired_channel_mix() if mixed else None)
        self.bn = deepcopy(c.bn)
        self.dynamic_gcn = deepcopy(c.dynamic_gcn)
        self.bn_ = deepcopy(c.bn_)
        self.fc = deepcopy(c.fc)

    def electrode_features(self,x):
        if x.ndim!=4 or tuple(x.shape[1:])!=(1,32,512):
            raise ValueError("M11 expects [B,1,32,512], 4 seconds at 128 Hz")
        branches = [op(x) for op in self.stem]
        seq = self.scales(branches)
        if self.mix is not None:
            # The matched control changes only the basis seen by the window encoder.
            seq = (self.mix @ seq.flatten(2)).reshape_as(seq)
        z = self.windows(seq).flatten(2)
        if self.mix is not None:
            z = self.mix.T @ z
        return F.relu(z*self.local_filter_weight-self.local_filter_bias)

    def classify(self,z):
        region = self.group_map @ z              # first cross-electrode reduction in M11
        h = self.bn_(self.dynamic_gcn(self.bn(region)))
        return self.fc(h.flatten(1))

    def forward(self,x):
        return self.classify(self.electrode_features(x))


def build_from_m1(m1,arm='M11',permutation=None):
    """Ablations modify only the indicated proposed mechanism."""
    options={'M11':{},'M11-mix':{'mixed':True},'M11-equal':{'adaptive':False},'M11-index':{'aligned':False},
             'M11-sum':{'normalized':False},'M11-random':{'permutation':permutation}}
    if arm not in options:
        raise ValueError(arm)
    if (arm=='M11-random')!=(permutation is not None):
        raise ValueError("Only M11-random takes a saved permutation")
    if arm=='M11-random':
        fake=topology(GROUPS,permutation)>0
        true=topology()>0
        if torch.equal(fake.T.float() @ fake.float(),true.T.float() @ true.float()):
            raise ValueError("Reassign electrodes, do not only rename groups")
    # Isolate initializer RNG so equal-gate ablation gets the same window params.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(torch.initial_seed()+11000)
        model=ElectrodeTimeATDGNN(m1,**options[arm])
    return model


def build(name,config,graph,permutation=None):
    """Same call signature as the archived window experiment. Build on CPU first."""
    if (list(config.input_shape)!=[1,32,512] or config.target_rate!=128 or
            config.pool!=16 or config.pool_step_rate!=.25 or config.graph_type!='fro' or
            config.num_class!=2 or config.T!=64 or config.hidden!=32):
        raise ValueError("Incompatible configuration. Use the frozen DEAP-A Fro protocol.")
    from ..candidates import Candidate
    return build_from_m1(Candidate('M1',config,graph),name,permutation)

