"""Default to the existing R0 layout. Restrict new runs to dedicated subdirectories."""
import os,re
def run_path(root):
    seed=int(os.environ.get('R0_SEED','42'))
    name=os.environ.get('PHASE5_RUN')
    if not name:return root/f'models/r0_s{seed}'
    if re.fullmatch(r'live_[a-f0-9]{16}_s44',name) and seed==44:
        return root/'models/live'/name
    if not re.fullmatch(r'r[123]_(feedback|random|matched|balanced)_s'+str(seed),name):raise ValueError(name)
    return root/'models/phase5'/name
