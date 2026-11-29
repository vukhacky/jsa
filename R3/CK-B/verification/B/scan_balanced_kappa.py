#!/usr/bin/env python3
"""Finite balanced-outer exploration; floating-point diagnostics, not proof."""
from __future__ import annotations
import itertools
import json
from pathlib import Path
import time
import numpy as np

started = time.monotonic()
outside_bits = 3
size = 1 << outside_bits
masks = []
rows = []
for positives in itertools.combinations(range(2*size), size):
    row = np.full(2*size, -1.0)
    row[list(positives)] = 1.0
    rows.append(row)
    masks.append(sum(1 << k for k in positives))
q = np.asarray(rows)
a = (q[:, size:] + q[:, :size])/2
b = (q[:, size:] - q[:, :size])/2
distances = np.array([[(x ^ y).bit_count() for y in range(size)] for x in range(size)])
records = []
for eta in (0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.65,0.7,1/np.sqrt(2),0.75,0.8,0.9,0.95):
    noise = ((1+eta)/2)**(outside_bits-distances) * ((1-eta)/2)**distances
    aa = a @ noise
    bb = b @ noise
    cplus, cminus = (1+aa)/2, (1-aa)/2
    tplus, tminus = bb/(1+aa), -bb/(1-aa)
    if max(np.max(np.abs(tplus)), np.max(np.abs(tminus))) > 1 + 1e-12:
        raise AssertionError("invalid posterior ratio")
    tplus, tminus = np.clip(tplus,-1,1), np.clip(tminus,-1,1)
    for comparator in (0.0,0.1,0.5,0.9):
        if comparator == 0:
            ap, am = tplus**2, tminus**2
            bp, bm = tplus**3, tminus**3
        else:
            denom_a = np.arctanh(comparator)
            denom_b = denom_a-comparator
            ap = tplus*np.arctanh(comparator*tplus)/denom_a
            am = tminus*np.arctanh(comparator*tminus)/denom_a
            bp = (np.arctanh(comparator*tplus)-comparator*tplus)/denom_b
            bm = (np.arctanh(comparator*tminus)-comparator*tminus)/denom_b
        M = np.mean(cplus*ap+cminus*am,axis=1)
        N = np.mean(cplus*bp+cminus*bm,axis=1)
        ratio = np.divide(np.abs(N), M, out=np.zeros_like(M), where=M>1e-25)
        winner = int(np.argmax(ratio))
        records.append({"outside_correlation":float(eta), "comparator":float(comparator),
            "comparator_zero_is_limit":comparator==0,
            "maximum_ratio":float(ratio[winner]),
            "maximizer_truth_mask_hex":f"{masks[winner]:04x}",
            "M_at_maximizer":float(M[winner]), "N_at_maximizer":float(N[winner]),
            "finite_dimension_upper_bound":float(1-2*((1-eta)/2)**outside_bits),
            "hypothetical_2eta_squared_bound":float(min(1,2*eta**2))})

result={"classification":"exhaustive finite truth-table enumeration with ordinary floating-point profile evaluation; not a certificate",
        "outside_bits":outside_bits,"total_balanced_truth_tables":len(masks),
        "truth_table_convention":"S=-1 on first 8 entries, S=+1 on last 8; least significant outside bit first",
        "elapsed_seconds":time.monotonic()-started,"records":records}
target=Path(__file__).with_suffix('.json')
target.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({"tables":len(masks),"seconds":result['elapsed_seconds'],
                  "limit_comparator_records":[x for x in records if x['comparator']==0]},indent=2))
