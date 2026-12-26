"""A single layout intervention, keeping every module name, tensor and parameter of M1."""
from types import MethodType
from ..candidates import Candidate
import torch
import numpy as np
import h5py
from ..local import BASE

def arranged(integrator,x):
    b,f,c,n=x.shape
    assert (f,c,n)==(64,32,347)
    x=x.permute(0,2,1,3).contiguous().reshape(b,c,f*n)
    return integrator.conv(x)

def build(name,config,graph):
    assert name in ('M1','M1-E')
    net=Candidate('M1',config,graph)
    if name=='M1-E':
        layer=net.core.feature_integrator
        layer.forward=MethodType(arranged,layer)
    return net

def data(sid,partition):
    """Use the frozen training and validation indices only. Do not build a test loader."""
    assert 0<=sid<=3
    pairs=[]
    fit,val=partition['train_units'],partition['val_units']
    assert len(val)==5 and len(fit) in (21,22) and len(set(fit+val))==len(fit)+5
    with h5py.File(BASE/f'data_eeg_DEAP_A_v26_stim/sub{sid}.hdf','r') as h:
        assert [h.attrs[k] for k in ('fs','source_start','source_stop')]==[128,384,8064]
        for ids in (fit,val):
            x=np.stack([h['data'][i] for i in ids])
            y=np.stack([h['label'][i] for i in ids])
            assert x.shape==(len(ids),15,1,32,512) and np.isfinite(x).all()
            assert set(y.flat)=={0,1} and np.all(y==y[:,:1])
            if ids is fit:
                a=x.astype('float64')
                mu=a.mean((0,1,2,4));sd=a.std((0,1,2,4))
                assert min(sd)>0
            z=(x.reshape(-1,1,32,512)-mu[:,None])/sd[:,None]
            pairs.append(torch.utils.data.TensorDataset(torch.from_numpy(z.astype('float32')),
                         torch.from_numpy(y.reshape(-1).astype('int64'))))
    return pairs,np.stack((mu,sd),1).tolist()

def scores(y,pred):
    c=np.bincount(2*np.asarray(y)+np.asarray(pred),minlength=4).reshape(2,2)
    assert c.sum()==75 and min(c.sum(1))>0
    recall=c.diagonal()/c.sum(1)
    return dict(acc=float(c.trace()/c.sum()),balanced=float(recall.mean()),low=float(recall[0]),
                high=float(recall[1]),f1=float((c.diagonal()/(c.sum(0)+c.sum(1))).sum()),confusion=c.tolist())
