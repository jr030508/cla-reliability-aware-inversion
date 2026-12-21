"""Check extracted release data, without training or dispersion simulation."""
import argparse,csv,hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
def require(test,message):
    if not test:raise ValueError(message)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all',action='store_true',help='Require all three release assets to be extracted')
    parser.add_argument('--compare',action='store_true',help='Check regenerated statistical tables against reference tables')
    parser.add_argument('--mask',action='store_true',help='Check the 72 regenerated mask error rows')
    args=parser.parse_args()
    with (root/'files.csv').open() as f:
        for row in csv.DictReader(f):
            path=root/row['path']
            if not args.all and 'replay' not in row['asset'] and not path.is_file():continue
            require(path.stat().st_size==int(row['bytes']),row['path'])
            require(hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'],row['path'])
    d=np.load(root/'runs/design.npz',allow_pickle=False)
    ids=[d[k] for k in ('train','validation','calibration','test')]
    require(list(map(len,ids))==[12000,2000,2000,4000],'split sizes')
    np.testing.assert_array_equal(np.sort(np.concatenate(ids)),np.arange(20000))
    for seed in range(42,49):
        pred=np.load(root/f'runs/joint{seed}.npz',allow_pickle=False)['pred']
        require(pred.shape==(6000,7) and np.isfinite(pred).all(),str(seed))
    masks=pd.read_csv(root/'structured_outage_masks.csv')
    np.testing.assert_array_equal(masks.receptor_id,np.arange(1,137))
    np.testing.assert_array_equal(masks.iloc[:,3:].sum().values,[46,45,45,34,34,34,34])
    for cols in (masks.iloc[:,3:6],masks.iloc[:,6:]):require(cols.sum(axis=1).eq(1).all(),'mask partition')
    print('Release files, splits, predictions and station partitions verified.')
    def compare(file,tol):
        actual=pd.read_csv(root/'results'/file)
        ref=pd.read_csv(root/'reference'/file)
        pd.testing.assert_frame_equal(actual,ref,check_dtype=False,check_exact=False,atol=tol,rtol=tol)
        print(file,len(ref),'rows verified')
    if args.compare:
        for f in sorted((root/'reference').glob('*.csv')):
            if f.name.startswith(('mask_', 'joint','training_','perturbations','repeat_prediction')):continue
            compare(f.name,1e-8)
    if args.mask:
        for file in ['mask_residual_metrics_by_seed.csv','mask_residual_summary.csv']:compare(file,1e-5)
if __name__=='__main__':main()
