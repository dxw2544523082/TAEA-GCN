"""DEAP window phase. Only the last window start changes relative to each matched parent."""
from types import MethodType
from ..electrode.model import build as parent
from ..local import BASE
import torch,numpy as np,h5py
OLD=tuple(range(0,284,16))
NEW=OLD[:-1]+(283,)

def covered(self,x):
        batch_size, _, length = x.shape
        # 使用列表收集所有窗口的输出
        window_outputs = []

        assert (length,self.window_size,self.stride)==(347,64,16)
        for window_start in NEW:
            window_end = window_start + self.window_size
            window = x[:, :, window_start:window_end]
            window = window.permute(0, 2, 1)

            window = self.layer_norm1(window)
            attn_output, _ = self.multi_head_attention(window, window, window)
            attn_output = self.layer_norm2(attn_output + window)
            tcn_input = attn_output.permute(0, 2, 1)
            tcn_output = self.tcn_block(tcn_input)

            window_outputs.append(tcn_output)

        # 将所有窗口的输出沿着时间维度堆叠起来，形成一个新的维度
        stacked_outputs = torch.stack(window_outputs, dim=2)
        # 重新排列维度以匹配卷积层的输入要求
        stacked_outputs = stacked_outputs.permute(0, 3, 1, 2).reshape(batch_size, 32, -1)
        # 通过融合层整合所有窗口的输出
        fused_output = self.fusion_conv(stacked_outputs)

        return fused_output

def build(name,config,graph):
    assert name in ('M1','M1-E','M1-W','M1-EW')
    net=parent('M1-E' if name in ('M1-E','M1-EW') else 'M1',config,graph)
    if name in ('M1-W','M1-EW'):
        sw=net.core.sliding_window_processor
        sw.forward=MethodType(covered,sw)
    return net

def data(sid,partition):
    """Use the frozen training and validation indices only. Do not build a test loader."""
    assert 0<=sid<=31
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


