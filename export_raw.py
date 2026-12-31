import sys, torch
from pathlib import Path
from model import load_checkpoint, N_FEATURES
p=Path(sys.argv[1]); out=Path(sys.argv[2])
net,meta=load_checkpoint(p, map_location='cpu')
with torch.no_grad():
    raw=torch.cat([net.W.weight[:N_FEATURES].reshape(-1), net.b1, net.w2, net.b2.reshape(1)]).detach().float().cpu().numpy()
raw.tofile(out)
print('wrote', out, raw.size, 'floats')
