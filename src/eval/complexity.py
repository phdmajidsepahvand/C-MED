import time
import numpy as np
def benchmark(model,device,teacher=False,repeats=100,warmup=20):
    import torch
    model.eval()
    eeg=torch.zeros(1,256,32,device=device)
    face=torch.zeros(1,10,650,device=device);mask=torch.ones(1,10,dtype=torch.bool,device=device)
    def forward():return model(eeg,face,mask) if teacher else model(eeg)
    def sync():
        if str(device).startswith("cuda"):torch.cuda.synchronize(device)
    def measure(f):
        for _ in range(warmup):f()
        sync();times=[]
        for _ in range(repeats):
            sync();t=time.perf_counter();f();sync();times.append((time.perf_counter()-t)*1000)
        return float(np.mean(times)),float(np.std(times,ddof=1))
    with torch.inference_mode():
        if str(device).startswith("cuda"):torch.cuda.reset_peak_memory_stats(device)
        mean,sd=measure(forward)
        z=torch.zeros(1,256,device=device);head_mean,head_sd=measure(lambda:model.head(z))
    return {"parameters":sum(p.numel() for p in model.parameters()),"encoder_parameters":sum(p.numel() for p in model.eeg_encoder.parameters()),"head_parameters":sum(p.numel() for p in model.head.parameters()),"latency_ms":mean,"latency_sd_ms":sd,"head_latency_ms":head_mean,"head_latency_sd_ms":head_sd,"device":torch.cuda.get_device_name(device) if str(device).startswith("cuda") else "cpu","peak_memory_mb":torch.cuda.max_memory_allocated(device)/1024**2 if str(device).startswith("cuda") else None,"repeats":repeats}
