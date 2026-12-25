"""DTU-specific graph profiles. Bounds are always verified on the GPU."""
def sprint_capacity(name, limit):
    # 15-scene V5 training peaks with headroom. Keep the historical hard
    # capacity for unmeasured scenes and as a retry target on overflow.
    initial = {24:172032,37:221184,40:212992,55:155648,63:188416,
               65:131072,69:139264,83:131072,97:147456,105:147456,
               106:122880,110:114688,114:122880,118:114688,122:106496}
    return min(limit,initial.get(int(name[4:]),limit))
