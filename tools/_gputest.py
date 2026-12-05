import torch
print('avail', torch.cuda.is_available(), flush=True)
x = torch.randn(4, device='cuda:1')
torch.cuda.synchronize()
print('ok', x.sum().item(), flush=True)
