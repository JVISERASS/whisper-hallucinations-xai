import torch

# El entorno conda base tiene cuDNN 9.19 (cu13) sobre torch 2.6+cu124 → CUDNN_STATUS_NOT_INITIALIZED.
# Whisper sólo usa 2 Conv1d: se desactiva cuDNN y PyTorch usa sus kernels CUDA nativos.
torch.backends.cudnn.enabled = False
