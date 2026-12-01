from typing import Any, Dict, List, Optional, Tuple, Union
import torch

from transformers.cache_utils import Cache

class KCompressionCache(Cache):

    def __init__(self, num_layers: int, block_size: int) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.block_size = block_size
        # initialize caches for each layer
        self.k_compressed: Dict[int, Optional[torch.Tensor]] = {}
        self.k_remainder: Dict[int, Optional[torch.Tensor]] = {}
        self._remainder_lens: Dict[int, int] = {}
        for layer in range(num_layers):
            self.k_compressed[layer] = None  
            self.k_remainder[layer] = None  
            self._remainder_lens[layer] = 0

    def __getitem__(self, layer_idx: int) -> List[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        # Return a tuple of (k_cache, k_remainder) for a given layer.
        return [(self.k_compressed[layer_idx], self.k_remainder[layer_idx])]

    def batch_select_indices(self, indices: torch.Tensor):
        for layer in range(self.num_layers):
            self.k_compressed[layer] = self.k_compressed[layer][indices, ...]
            self.k_remainder[layer] = self.k_remainder[layer][indices, ...]

    def get_k_remainder(self, layer_idx: int) -> torch.Tensor:
        return self.k_remainder[layer_idx]

    def update(
        self,
        layer_idx: int,
        k: Optional[torch.Tensor] = None,
        k_compressed: Optional[torch.Tensor] = None,
        k_remainder: Optional[torch.Tensor] = None, 
        is_decode: bool = False,
        max_seqlen: Optional[int] = None,
    ) -> torch.Tensor:

        if k_compressed is not None:
            if is_decode:
                self.k_compressed[layer_idx][:, -1:, :, :] = k_compressed
            else:
                self.k_compressed[layer_idx] = k_compressed
                bsz = k_compressed.shape[0]
                self.k_remainder[layer_idx] = torch.zeros(
                    [bsz, self.block_size, k_compressed.shape[2], k_compressed.shape[3]], device=k_compressed.device, dtype=k_compressed.dtype)
                if k_remainder is not None:        
                    self.k_remainder[layer_idx][:, :k_remainder.shape[1],] = k_remainder
                self._remainder_lens[layer_idx] = k_remainder.shape[1] if k_remainder is not None else 0
                
                if layer_idx == 0:
                    self.remainder_len = self._remainder_lens[layer_idx]


        elif k is not None:
            remainder_len = self._remainder_lens[layer_idx]
            self.k_remainder[layer_idx][:, remainder_len:remainder_len + 1, :, :] = k
            remainder_len = (remainder_len + 1) % self.block_size
            self._remainder_lens[layer_idx] = remainder_len
            if layer_idx == 0:
                self.remainder_len = remainder_len
            if remainder_len == 1:
                b, _, h, d = self.k_compressed[layer_idx].shape
                dtype, devcie = self.k_compressed[layer_idx].dtype, self.k_compressed[layer_idx].device
                self.k_compressed[layer_idx] = torch.cat(
                    [self.k_compressed[layer_idx], torch.zeros([b, 1, h, d], device=devcie, dtype=dtype)], dim=1)

        return self.k_compressed[layer_idx]
