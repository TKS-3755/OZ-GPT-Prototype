--- START OF FILE OZ GPT/data/loader.py ---

import torch
import mmap
from torch.utils.data import Dataset

class ExtremeContextDataset(Dataset):
    """
    Hardware-aware demand-paging loader. Uses OS-level async prefetching.
    """
    def __init__(self, path, block_size):
        self.block_size = block_size
        self.file = open(path, "rb")
        self.mm = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        
        # Instruct Linux Kernel to aggressively read-ahead
        if hasattr(mmap, 'MADV_SEQUENTIAL'):
            self.mm.madvise(mmap.MADV_SEQUENTIAL)
        
        self.data_view = memoryview(self.mm).cast('H') 
        self.effective_length = len(self.data_view) - block_size - 1

    def __len__(self):
        return self.effective_length

    def __getitem__(self, i):
        chunk = self.data_view[i : i + self.block_size + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y