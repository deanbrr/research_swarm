"""Fingerprints of the public dev file, to be hard-coded into the point-in-time probe candidate (v7).

Usage: python -I checksums.py <train.npz>
"""
import sys

import numpy as np

z = np.load(sys.argv[1])
F = z["features"].astype(np.float64)
R = z["fwd_returns"].astype(np.float64)
T = F.shape[0]
wf = (np.arange(F.size, dtype=np.float64) % 97.0).reshape(F.shape)
print("features: shape %s dtype in file %s" % (F.shape, z["features"].dtype))
print("FSUM = %r" % float(F.sum()))
print("FWSUM = %r" % float((F * wf).sum()))
Rp = R[: T - 1]
wr = (np.arange(Rp.size, dtype=np.float64) % 89.0).reshape(Rp.shape)
print("returns rows 0..%d: shape %s" % (T - 2, Rp.shape))
print("RSUM = %r" % float(Rp.sum()))
print("RWSUM = %r" % float((Rp * wr).sum()))
print("F[1499, 39, 11] = %r ; F[0, 0, 0] = %r ; R[1498, 39] = %r" % (float(F[1499, 39, 11]), float(F[0, 0, 0]), float(R[1498, 39])))
