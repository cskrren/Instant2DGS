"""Extend the event backing plane to cover unusually long transparent rays."""
from pathlib import Path
from graph_patch import once
import sys
p=Path(sys.argv[1])/'cuda_rasterizer'
for file,old,new in [('rasterizer_impl.cu','(2 + 3 * 144) * N','(2 + 3 * 512) * N'),('render_forward.cu','int CAP = 144;','int CAP = 512;')]:
    f=p/file
    f.write_text(once(f.read_text(),old,new))
