#!/usr/bin/env python3
"""Run every finite verifier and record hashes and return codes."""
from pathlib import Path
import argparse, hashlib, json, platform, subprocess, sys, time
if not __debug__:
    raise RuntimeError('Assertions must remain enabled; do not use -O/-OO')
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--jobs',type=int,default=1,help='parallel worker count inside each compact verifier')
parser.add_argument('--with-symbolic',action='store_true',help='include optional SymPy cross-checks')
args=parser.parse_args()
if args.jobs<1:parser.error('--jobs must be positive')
cases=[('small_time','verify_small_time.py',[]),('upper_mean_rational','verify_upper_mean_rational.py',[]),('tail_constants','verify_tail_constants.py',[]),('compact_decimal','verify_compact_decimal.py',['--jobs',str(args.jobs)]),('compact_dyadic','verify_compact_dyadic.py',['--jobs',str(args.jobs)])]
if args.with_symbolic:cases += [('upper_mean_symbolic','verify_upper_mean_symbolic.py',[]),('manuscript_algebra','verify_manuscript_algebra.py',[]),('application_algebra','verify_application_algebra.py',[])]
(ROOT/'runs').mkdir(exist_ok=True)
records=[]
for name,fn,params in cases:
    script=ROOT/'code'/fn
    log=ROOT/'runs'/(name+'_replay.log')
    start=time.perf_counter()
    with log.open('w') as output:
        result=subprocess.run([sys.executable,str(script),*params],cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
    records.append({'name':name,'script':'code/'+fn,'sha256':hashlib.sha256(script.read_bytes()).hexdigest(),'returncode':result.returncode,'seconds':time.perf_counter()-start,'log':'runs/'+log.name})
    report={'status':'PASS' if all(r['returncode']==0 for r in records) else 'FAIL','python':platform.python_version(),'platform':platform.platform(),'executions':records}
    (ROOT/'runs'/'VERIFICATION_STATUS.json').write_text(json.dumps(report,indent=2))
    print(name, 'PASS' if result.returncode==0 else 'FAIL',flush=True)
    if result.returncode:sys.exit(result.returncode)
print('PASS:',len(records),'complete verifier runs',flush=True)
