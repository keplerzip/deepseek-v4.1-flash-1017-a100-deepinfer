"""Compile exact PR66792 Triton kernels for SM80, without launching any GPU."""
import hashlib
import json
from pathlib import Path
import time
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import vllm.platforms
from vllm.platforms.interface import Platform,PlatformEnum,DeviceCapability

class CrossCompileSM80(Platform):
    _enum=PlatformEnum.CUDA
    device_type='cuda'
    @classmethod
    def get_device_capability(cls,device_id=0):return DeviceCapability(8,0)

vllm.platforms._current_platform=CrossCompileSM80()
from vllm.v1.sample.ops import topk_topp_triton as kernel

out=Path('/out');out.mkdir(exist_ok=True)
types={torch.float32:'fp32',torch.float64:'fp64',torch.int32:'i32',torch.int64:'i64'}
rows=[]
for vocab in (129280,129281):
    workspace=kernel.allocate(torch.device('cpu'),1,vocab)
    logits=torch.empty((1,vocab),dtype=torch.float32)
    args=kernel.kernel_args(logits,torch.empty(1,dtype=torch.int32),torch.empty(1,dtype=torch.float32),True,True,workspace,108)
    for fn,kwargs,options in ((kernel._levels_kernel,args[0],kernel.LEVELS_OPTS),
                              (kernel._filter_kernel,args[1],kernel.FILTER_OPTS)):
        signature={};constants={}
        for index,name in enumerate(fn.arg_names):
            value=kwargs[name]
            if index in fn.constexprs:constants[name]=value
            elif isinstance(value,torch.Tensor):signature[name]='*'+types[value.dtype]
            elif isinstance(value,float):signature[name]='fp32'
            else:signature[name]='i32'
        started=time.monotonic()
        compiled=triton.compile(ASTSource(fn=fn,signature=signature,constexprs=constants),
                               target=GPUTarget('cuda',80,32),options=options)
        name=fn.__name__+'-'+str(vocab)
        for ext in ('ptx','cubin'):
            data=compiled.asm[ext];data=data.encode() if isinstance(data,str) else data
            (out/(name+'.'+ext)).write_bytes(data)
        row=dict(kernel=fn.__name__,vocab=vocab,target='sm_80',seconds=time.monotonic()-started,
                 shared_bytes=compiled.metadata.shared,registers=getattr(compiled,'n_regs',None),
                 cubin_sha256=hashlib.sha256(compiled.asm['cubin']).hexdigest())
        rows.append(row);print(json.dumps(row),flush=True)
(out/'sm80-sampler-compile.json').write_text(json.dumps(dict(status='PASS',gpu_executed=False,
    scope='PTX/CUBIN compilation only; no numeric or barrier execution proof',variants=rows),indent=2)+'\n')
