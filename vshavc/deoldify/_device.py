import os
from enum import Enum
from .device_id import DeviceId

#NOTE:  This must be called first before any torch imports in order to work properly!

class DeviceException(Exception):
    pass

class _Device:
    def __init__(self):
        # NOTE: record the CPU state WITHOUT touching CUDA_VISIBLE_DEVICES here (issue #13):
        # torch may be imported right after this module, and on Linux initialising CUDA with
        # no visible device poisons it ("No CUDA GPUs are available" even after the real
        # device is set later). The env var is written by set() once the actual device is
        # chosen (vshavc/__init__.py already presets CUDA_VISIBLE_DEVICES="0" before any
        # vshavc import, so the availability check at torch-import time sees the GPU).
        self._current_device = DeviceId.CPU

    def is_gpu(self):
        ''' Returns `True` if the current device is GPU, `False` otherwise. '''
        return self.current() is not DeviceId.CPU
  
    def current(self):
        return self._current_device

    def set(self, device:DeviceId):     
        if device == DeviceId.CPU:
            os.environ['CUDA_VISIBLE_DEVICES']=''
        else:
            os.environ['CUDA_VISIBLE_DEVICES']=str(device.value)
            import torch
            torch.backends.cudnn.benchmark=False
        
        self._current_device = device    
        return device