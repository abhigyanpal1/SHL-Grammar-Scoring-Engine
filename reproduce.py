"""Post-competition reconstruction of the archived final refinement stage."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

BASE = 'SUBMIT_GEOMETRY_ABSOLUTE_FINAL_ROBUST_OPT.csv'
AUDIT = 'LIVE_WAVLM_GLOBAL_S025_ROW_AUDIT.csv'

def reproduce(base, audit, scale=3.70):
    if base.filename.duplicated().any() or audit.filename.duplicated().any():
        raise ValueError('Duplicate filenames')
    if set(base.filename) != set(audit.filename):
        raise ValueError('Filename sets differ')
    aligned = audit.set_index('filename').loc[base.filename]
    x = base.label.to_numpy(dtype=float)
    y = aligned.candidate.to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite predictions')
    np.testing.assert_allclose(x, aligned.champion_02929, atol=1e-12, rtol=0)
    result = base[['filename','label']].copy()
    result['label'] = x + (scale / 0.25) * (y - x)
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=Path('artifacts') / BASE)
    p.add_argument('--audit', type=Path, default=Path('artifacts') / AUDIT)
    p.add_argument('--scale', type=float, default=3.70)
    p.add_argument('--output', type=Path, default=Path('outputs/abhigyan_pal.csv'))
    p.add_argument('--reference', type=Path)
    a = p.parse_args()
    result = reproduce(pd.read_csv(a.base), pd.read_csv(a.audit), a.scale)
    if a.reference:
        ref = pd.read_csv(a.reference)
        if ref.filename.duplicated().any() or set(ref.filename) != set(result.filename):
            raise ValueError('Reference filenames differ')
        target = ref.set_index('filename').loc[result.filename].label.to_numpy()
        np.testing.assert_allclose(result.label, target, atol=1e-12, rtol=0)
        print(f'Verified {len(result)} predictions; max absolute error: {np.max(np.abs(result.label-target)):.3g}')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(a.output, index=False)
    print(f'Wrote {a.output}')

if __name__ == '__main__':
    main()
