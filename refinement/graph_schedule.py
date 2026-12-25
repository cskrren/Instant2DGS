"""Resolve a graph schedule once, before timing. All segments share optimizer state."""
def schedules(spec,steps,configs):
    if not spec:
        return [[(j,steps)] for j in range(len(configs))]
    plans=[]
    for run in spec.split(','):
        pieces=run.split('+')
        plan=[]
        used=0
        for i,part in enumerate(pieces):
            index,sep,count=part.partition('@')
            j=int(index)
            if not 0<=j<len(configs) or (not sep and i+1!=len(pieces)):
                raise ValueError('expected graph index and optional @length on the last segment')
            k=int(count) if sep else steps-used
            if k<=0:raise ValueError('empty or negative segment')
            plan.append((j,k))
            used+=k
        if used!=steps or len({(configs[i][1],configs[i][2]) for i,_ in plan})!=1:
            raise ValueError('need equal caps and loss type, and exactly steps updates per plan')
        plans.append(plan)
    if len(plans)>1 and len(configs)==1:raise ValueError('multiple plans need multiple graph variants')
    return plans
