"""Echo Studio. Standalone synthetic experiment with the existing 17-joint rig."""
import os
for setting in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[setting]='1'
