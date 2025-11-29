import torch, os
print("Visible devices:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("Device count:", torch.cuda.device_count())
print("Using device:", torch.cuda.current_device())
print("Device name:", torch.cuda.get_device_name(0))

