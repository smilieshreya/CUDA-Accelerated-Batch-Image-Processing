"""Package evidence from a successful CUDA execution, not simulated results."""
import csv
import pathlib
import shutil
import sys
import zipfile

inputs, outputs, artifacts = map(pathlib.Path, sys.argv[1:4])
count = int(sys.argv[4])
with (outputs/'metrics.csv').open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == count and all(r['verified']=='PASS' for r in rows)
assert len(list(outputs.glob('*.pgm'))) == 3*count
shutil.copy2(outputs/'metrics.csv', artifacts/'metrics.csv')
# Convert portable image files to PNG using only Python standard library.
import struct
import zlib

def png(src, dst):
    magic, dims, peak, pixels = src.read_bytes().split(b'\n', 3)
    w,h = map(int,dims.split()); channels = 3 if magic == b'P6' else 1
    def chunk(tag, data):
        return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xffffffff)
    raw=b''.join(b'\0'+pixels[y*w*channels:(y+1)*w*channels] for y in range(h))
    dst.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2 if channels==3 else 0,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))
for r in rows[:10]:
    name=pathlib.Path(r['image']).stem
    png(inputs/r['image'], artifacts/(name+'_before.png'))
    for stage in ('gray','blur','edge'):
        png(outputs/(name+'_'+stage+'.pgm'),artifacts/(name+'_'+stage+'.png'))
with zipfile.ZipFile('proof_of_execution.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(artifacts.iterdir()):
        if p.is_file(): z.write(p,'artifacts/'+p.name)
print('Created proof_of_execution.zip')
