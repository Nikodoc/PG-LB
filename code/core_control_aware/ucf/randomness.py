"""Named streams never share mutable RNG state across policies or branches."""
import hashlib
import numpy as np

def seed_for(seed, *keys):
    raw = '|'.join(map(str, (seed,) + keys)).encode()
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), 'little')

def rng_for(seed, *keys):
    return np.random.default_rng(seed_for(seed, *keys))

SPLITS = {'train': list(range(100, 108)), 'validation': list(range(200, 204)),
          'calibration': list(range(300, 308)), 'test': list(range(1100, 1110))}
