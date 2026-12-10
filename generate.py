"""Generate deterministic RGB test images without external dependencies."""
import argparse
import pathlib
import random

p = argparse.ArgumentParser()
p.add_argument('--count', type=int, default=300)
p.add_argument('--size', type=int, default=128)
p.add_argument('--output', default='inputs')
a = p.parse_args()
assert a.count > 0 and 16 <= a.size <= 4096
folder = pathlib.Path(a.output)
folder.mkdir(parents=True, exist_ok=True)
rng = random.Random(42)
for i in range(a.count):
    s = a.size
    cx, cy = rng.randrange(s), rng.randrange(s)
    radius = rng.randrange(max(2,s//8), max(3,s//3))
    pixels = bytearray()
    for y in range(s):
        for x in range(s):
            inside = (x-cx)**2 + (y-cy)**2 < radius**2
            stripe = ((x+y+i) // 12) % 2
            noise = rng.randrange(20)
            pixels.extend(((x*255//s+noise)%256, 220 if inside else 35+stripe*50, (y*255//s+i)%256))
    (folder / f'image_{i:04d}.ppm').write_bytes(f'P6\n{s} {s}\n255\n'.encode()+pixels)
print(f'Generated {a.count} images of {a.size}x{a.size}')
