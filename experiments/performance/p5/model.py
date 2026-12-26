"""P5 adapters. No modifications to frozen P4 or upstream models."""
from ..m11_dev.model import build as archived
from ..window.model import data as raw
from models import models as m
from torch import nn
import torch
import numpy as np

OLD=('EEGNet','TSception','LGGNet-Fro','M0','M1','M11')
NEW={'ShallowConvNet':'浅层卷积','DeepConvNet':'深层卷积','EEG-TCNet':'紧凑时间卷积',
     'TCNet-Fusion':'时间卷积特征拼接','ATCNet':'五窗注意力时间卷积','DGCNN':'五频带差分熵图网络'}
ORDER=('EEGNet','DeepConvNet','ShallowConvNet','TSception','EEG-TCNet','TCNet-Fusion','ATCNet','DGCNN','LGGNet-Fro','M0','M1','M11')
class SupportSum(m.Chebynet):
    def forward(self,x,L):
        supports=self.generate_cheby_adj(L,self.K,x.device)
        result=self.gc1[0](x,supports[0])
        for i in range(1,len(self.gc1)):
            result=result+self.gc1[i](x,supports[i])
        return torch.relu(result)

class Graph(m.DGCNN):
    def __init__(self):
        nn.Module.__init__(self)
        self.batch_size=64
        self.K=40
        self.layer1=SupportSum([64,32,5],self.K,64)
        self.BN1=nn.BatchNorm1d(5)
        self.fc1=m.Linear(32*64,32)
        self.fc2=m.Linear(32,8)
        self.fc3=m.Linear(8,2)
        self.A=nn.Parameter(torch.empty(32,32))
        nn.init.xavier_normal_(self.A)

def build(name,p,graph):
    if name in OLD:return archived(name,p,graph)
    if name=='DGCNN':return Graph()
    if name in ('DeepConvNet','ShallowConvNet'):return getattr(m,name)(32,512,2)
    if name=='EEG-TCNet':return m.EEGTCNet(2,in_channels=32,kernLength=32)
    if name=='TCNet-Fusion':
        net=m.TCNet_Fusion((1,32,512),2,32,128)
        net.EEGNet_sep.conv1=nn.Conv2d(1,24,(1,32),padding='same',bias=False)
        for layer in net.modules():
            if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.reset_running_stats()
    elif name=='ATCNet':
        net=m.ATCNet((1,32,512),32,2,n_windows=5,eegn_F1=50,eegn_D=2,eegn_kernelSize=50,tcn_depth=2,activation='elu')
    else:raise KeyError(name)
    net.softmax=nn.Identity()
    return net

_cache={}
def data(sid,part,name):
    if name!='DGCNN':return raw(sid,part)
    from scipy.signal import butter,sosfiltfilt
    key=sid,tuple(part['train_units']),tuple(part['val_units'])
    if key not in _cache:
        ds,stats=raw(sid,part)
        result=[]
        for batch in ds:
            x,y=batch.tensors
            v=[]
            for band in ((1,4),(4,8),(8,14),(14,31),(31,50)):
                sos=butter(5,band,btype='bandpass',fs=128,output='sos')
                z=sosfiltfilt(sos,x.numpy(),axis=-1)
                v.append(.5*np.log(2*np.pi*np.e*np.maximum(z.var(axis=-1),1e-12)))
            de=torch.tensor(np.stack(v,-1),dtype=torch.float32)
            assert de.shape==(len(y),1,32,5) and de.isfinite().all()
            result.append(torch.utils.data.TensorDataset(de,y))
        _cache[key]=result,stats
    return _cache[key]

