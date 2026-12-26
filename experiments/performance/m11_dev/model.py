"""Local DEAP adapters. Common interface B,1,32,512 -> 2 logits."""
import torch
from torch import nn
from ..electrode_time.model import ElectrodeTimeATDGNN
from ..candidates import Candidate
from ..window.model import build as archived
from .arms import ARMS
from models.models import TSception, LGGNet, EEGNet
from experiments.v26.prepare import ORDER

class PairedTS(nn.Module):
    def __init__(self):
        super().__init__()
        # Homologous pairs in yi-ding-cs/TSception, code/prepare_data_DEAP.py.
        ids=list(range(14))+[16,17,19,20,21,22,24,25,26,27,28,29,30,31]
        self.register_buffer('sides',torch.tensor([ORDER.index(i) for i in ids]))
        self.net=TSception(2,(1,28,512),128,15,15,32,.5)
    def forward(self,x):
        return self.net(x.index_select(2,self.sides))

class Compact(EEGNet):
    def __init__(self):
        super().__init__(2,(1,32,512),128,dropout=.5)
        # Match temporal-only first convolution of Lawhern et al. EEGNet-8,2.
        self.EEGNet_sep.conv1=nn.Conv2d(1,8,(1,64),padding='same',bias=False)
    def forward(self,x):
        return self.dense(self.flatten(self.EEGNet_sep(x)))
    @torch.no_grad()
    def constrain(self):
        self.EEGNet_sep.depthwiseConv.weight.renorm_(2,0,1.)
        self.dense.weight.renorm_(2,0,.25)

def build(name,config,graph):
    assert list(config.input_shape)==[1,32,512] and config.target_rate==128
    assert config.hidden==32 and config.T==64 and config.dropout==.5 and config.graph_type=='fro'
    if name=='EEGNet':return Compact()
    if name=='TSception':return PairedTS()
    if name=='LGGNet-Fro':return LGGNet(2,(1,32,512),128,64,32,.5,16,.25,graph)
    if name=='M0':return Candidate(name,config,graph)
    if name in ('M1','M1-EW'):return archived(name,config,graph)
    c,w,e=ARMS[name]
    m1=Candidate('M1',config,graph)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(torch.initial_seed()+11000)
        return ElectrodeTimeATDGNN(m1,aligned=bool(c),adaptive=bool(w),mixed=not e)

