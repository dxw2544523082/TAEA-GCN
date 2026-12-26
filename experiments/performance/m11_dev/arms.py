"""Fixed scope. Importable by monitor and report without torch."""
ARMS={'M11-index-equal-mix':(0,0,0),'M11-index-equal':(0,0,1),'M11-mix':(1,1,0),
      'M11-index':(0,1,1),'M11-equal':(1,0,1),'M11':(1,1,1)}
MAIN=['EEGNet','TSception','LGGNet-Fro','M0','M1','M1-EW','M11']
NAMES={'M11':'中心对齐、动态融合、逐电极编码','M11-mix':'窗前混合、窗后还原',
       'M1':'绝对度归一化基线','M1-EW':'电极优先排列与末窗对齐','M0':'原始 AT-DGNN-Fro',
       'EEGNet':'EEGNet-8,2','TSception':'多尺度半球卷积','LGGNet-Fro':'局部与全局图网络',
       'M11-index-equal-mix':'序号、等权、混合','M11-index-equal':'序号、等权、逐电极',
       'M11-index':'按序号对齐','M11-equal':'有效尺度等权'}
assert set(NAMES)==set(MAIN)|set(ARMS)
def queue():
    return [dict(subject=s,model=m,seed=g,fold=f,task=f'P{s:02}_{m}_s{g}_f{f}')
            for g in (3407,3408,3409) for s in range(4) for f in range(3) for m in NAMES]

