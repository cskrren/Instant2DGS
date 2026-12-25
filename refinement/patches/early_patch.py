"""Optional approximation. Keep the contribution that first crosses a small T."""
from pathlib import Path
from graph_patch import once
import os,sys
f=Path(sys.argv[1])/'cuda_rasterizer'/'render_forward.cu'
tol=float(os.getenv('GG_STOP','0.01'))
assert 1.e-4 < tol < .1
s=once(f.read_text(),'            T = test_T;','''            T = test_T;
            // The crossing contribution must remain in the ray.
            done = T <= '''+str(tol)+'''f;''')
f.write_text(s)
