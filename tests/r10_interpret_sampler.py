"""Execute the near-tie regression through the actual Triton tier on CPU."""
import json
import torch
import triton
import triton.language as tl
from vllm.v1.sample.ops.topk_topp_triton import _tier

@triton.jit
def inspect_tier(x, l1, kept, l2, scratch, stats, result, C: tl.constexpr):
    maximum = tl.load(stats)
    total = tl.load(stats+1)
    ok, count = _tier(x, l1, kept, l2, scratch, 512, 131072, 0.2,
                      maximum, total, 131072, 8192, C, 1024)
    tl.store(result, ok.to(tl.int32))
    tl.store(result+1, count)

torch.set_num_threads(1)
vocab, n = 131072, 300
x = torch.full((vocab,),-10.)
maxima = torch.arange(n)*256
x[maxima] = 5.0 - 0.01*torch.randperm(n,generator=torch.Generator().manual_seed(41))/n
x[maxima+16] = 4.97
level1 = x.reshape(-1,16).amax(1)
level2 = level1.reshape(-1,16).amax(1)
maximum = x.max()
total = torch.exp(x.to(torch.float64)-maximum).sum()
stats = torch.tensor([maximum.item(),total.item()],dtype=torch.float32)
idx = torch.argsort(x,descending=True,stable=True)
mass = (x[idx].double()-maximum).exp()
reference = idx[(mass.cumsum(0)-mass) < (total*.2)]
rows=[]
for tier in (128,256):
    kept = torch.zeros(256,dtype=torch.int64)
    scratch = torch.zeros(2048,dtype=torch.int32)
    out = torch.zeros(2,dtype=torch.int32)
    inspect_tier[(1,)](x,level1,kept,level2,scratch,stats,out,tier)
    ok, count = out.tolist()
    if tier == 128:
        assert not ok and count > 64, (ok,count)
    else:
        assert ok and count == len(reference), (ok,count,len(reference))
        assert torch.equal((kept[:count] & 0xffffffff).long(),reference)
    rows.append({'tier':tier,'accept':bool(ok),'count':count})
print(json.dumps({'status':'PASS','triton':'interpreter','device':'CPU',
                  'reference_nucleus':len(reference),'tiers':rows}))
