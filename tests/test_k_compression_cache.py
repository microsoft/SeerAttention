"""CPU regressions for the cache; importing the package would require CUDA kernels."""
import importlib.util
import math
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F


spec = importlib.util.spec_from_file_location(
    "seer_cache_under_test",
    Path(__file__).resolve().parents[1] / "seer_attn/decode_sparse/cache_utils.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
KCompressionCache = module.KCompressionCache


def token(layer, position, batch=2):
    """Distinct layer, request and logical-token identifiers, exactly representable."""
    request = torch.arange(batch, dtype=torch.float64)[:, None, None, None]
    channel = torch.arange(2, dtype=torch.float64)[None, None, None, :]
    return layer * 100000 + request * 10000 + position * 8 + channel


def native_compress(block):
    """The native max/min/mean pooling layout with a fixed linear projection."""
    size = block.shape[1]
    pooled = torch.cat([
        F.max_pool3d(block, (size, 1, 1)),
        -F.max_pool3d(-block, (size, 1, 1)),
        F.avg_pool3d(block, (size, 1, 1)),
    ], dim=-1)
    return pooled[..., :2] + 2 * pooled[..., 2:4] + 4 * pooled[..., 4:6]


def reference_compress(block):
    # Independent reductions over full history, without any cache state/counters.
    return block.amax(1, keepdim=True) + 2 * block.amin(1, keepdim=True) + 4 * block.mean(1, keepdim=True)


def reference_keys(history, block_size):
    complete = history.shape[1] // block_size
    blocks = [reference_compress(history[:, i * block_size:(i + 1) * block_size]) for i in range(complete)]
    if history.shape[1] % block_size:
        blocks.append(torch.zeros_like(history[:, :1]))
    return torch.cat(blocks, dim=1)


class KCompressionCacheTest(unittest.TestCase):
    def run_history(self, layers, block_size, remainder, select_batch=False):
        cache = KCompressionCache(layers, block_size)
        length = block_size + remainder
        histories = [torch.cat([token(layer, t) for t in range(length)], 1) for layer in range(layers)]
        for layer, history in enumerate(histories):
            cache.update(
                layer_idx=layer,
                k_compressed=reference_keys(history, block_size),
                k_remainder=history[:, length - remainder:] if remainder else None,
                is_decode=False,
            )
        if select_batch:
            indices = torch.tensor([1, 0, 1])
            cache.batch_select_indices(indices)
            histories = [h[indices].clone() for h in histories]

        # At least two complete boundaries, including buffer reuse after wrap.
        for offset in range(2 * block_size + 2):
            position = length + offset
            order = range(layers) if offset % 2 == 0 else reversed(range(layers))
            for layer in order:
                current = token(layer, position, histories[layer].shape[0])
                histories[layer] = torch.cat((histories[layer], current), dim=1)
                history = histories[layer]
                returned = cache.update(k=current, layer_idx=layer, is_decode=True)
                self.assertIs(returned, cache.k_compressed[layer])
                self.assertEqual(returned.shape[1], math.ceil(history.shape[1] / block_size))
                torch.testing.assert_close(
                    cache.get_k_remainder(layer)[:, position % block_size:position % block_size + 1], current,
                    rtol=0, atol=0,
                )
                valid = history.shape[1] % block_size
                if valid:
                    torch.testing.assert_close(cache.get_k_remainder(layer)[:, :valid], history[:, -valid:], rtol=0, atol=0)
                else:
                    # Gate reads the complete block before finalizing its summary.
                    torch.testing.assert_close(cache.get_k_remainder(layer), history[:, -block_size:], rtol=0, atol=0)
                    cache.update(k_compressed=native_compress(cache.get_k_remainder(layer)), layer_idx=layer, is_decode=True)
                torch.testing.assert_close(cache.k_compressed[layer], reference_keys(history, block_size), rtol=0, atol=0)
            self.assertEqual(cache.remainder_len, (position + 1) % block_size)

    def test_prefill_decode_and_two_boundaries(self):
        for block_size in (4, 64):
            for layers in (1, 2, 4, 36):
                for remainder in (0, 1, block_size - 2, block_size - 1):
                    with self.subTest(block_size=block_size, layers=layers, remainder=remainder):
                        self.run_history(layers, block_size, remainder)

    def test_batch_selection_preserves_each_layer_history(self):
        for remainder in (0, 1, 2, 3):
            with self.subTest(remainder=remainder):
                self.run_history(4, 4, remainder, select_batch=True)

    def test_native_pooling_after_non_aligned_prefill(self):
        # Aligned blocks can hide a cyclic permutation because pooling ignores
        # order. A partial prefill instead leaves a hole and overwrites a key.
        for block_size in (4, 64):
            for remainder in (1, block_size - 2, block_size - 1):
                with self.subTest(block_size=block_size, remainder=remainder):
                    cache = KCompressionCache(2, block_size)
                    length = block_size + remainder
                    histories = [torch.cat([token(layer, p) for p in range(length)], 1) for layer in range(2)]
                    for layer, history in enumerate(histories):
                        cache.update(layer_idx=layer, k_compressed=reference_keys(history, block_size),
                                     k_remainder=history[:, -remainder:], is_decode=False)
                    for position in range(length, 2 * block_size):
                        for layer in range(2):
                            current = token(layer, position)
                            histories[layer] = torch.cat((histories[layer], current), 1)
                            cache.update(k=current, layer_idx=layer, is_decode=True)
                    for layer in range(2):
                        actual = native_compress(cache.get_k_remainder(layer))
                        expected = reference_compress(histories[layer][:, -block_size:])
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
