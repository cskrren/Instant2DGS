"""Training only. Reject tiles whose entire pixel box falls below the alpha cutoff."""
from pathlib import Path
import sys
from graph_patch import once
p=Path(sys.argv[1])/'cuda_rasterizer'/'rasterizer_impl.cu'
s=p.read_text()
s=once(s,'dim3 grid, uint32_t capacity = 0)', 'dim3 grid, uint32_t capacity = 0, const float4* conics = nullptr)')
s=once(s,'tile_grid, num_rendered);','tile_grid, num_rendered, geomState.conic_opacity);')
s=once(s,'        // For each tile that the bounding rect overlaps, emit a', '''        float4 q;
        float cutoff=0;
        if(conics) {
            q=conics[idx];
            if(q.w<1.f/255.f)return;
            cutoff=2.f*__logf(255.f*q.w)+0.005f;
        }
        // For each tile that the bounding rect overlaps, emit a''')
s=once(s,'                if (capacity && off >= capacity) return;', '''                if (capacity && off >= capacity) return;
                if(conics && q.x>0 && q.z>0 && q.y*q.y < .9999f*q.x*q.z) {
                    // Minimise the ellipse quadratic on the facing edges. Leave
                    // a subpixel margin and keep ill-conditioned ellipses.
                    const float lx=x*BLOCK_X-points_xy[idx].x-.01f, hx=lx+(BLOCK_X-1)+.02f;
                    const float ly=y*BLOCK_Y-points_xy[idx].y-.01f, hy=ly+(BLOCK_Y-1)+.02f;
                    const float a=fmaxf(lx,fminf(0.f,hx)), b=fmaxf(ly,fminf(0.f,hy));
                    const float u=fmaxf(lx,fminf(-q.y*b/q.x,hx)), v=fmaxf(ly,fminf(-q.y*a/q.z,hy));
                    const float m=fminf(q.x*a*a+2.f*q.y*a*v+q.z*v*v,
                                        q.x*u*u+2.f*q.y*u*b+q.z*b*b);
                    if(m>cutoff)continue;
                }''')
s=once(s,'    if (idx == 0)\n        ranges[currtile].x = 0;', '''    // Culled entries keep their pre-filled sentinel key and sort last.
    if (currtile==0xffffffffu) {
        if(idx && (point_list_keys[idx-1]>>32)!=0xffffffffu)
            ranges[point_list_keys[idx-1]>>32].y=idx;
        return;
    }
    if (idx == 0)
        ranges[currtile].x = 0;''')
p.write_text(s)
