import torch, sys
print('avail', torch.cuda.is_available(), flush=True)
try:
    torch.cuda.init()
    print('init ok', flush=True)
    print(torch.cuda.mem_get_info(), flush=True)
except Exception as e:
    print('err', type(e).__name__, e, flush=True)
