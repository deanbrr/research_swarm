"""skeptic.leakage red-team variant: form tanh(a) fitted on train rows outside fold 1 only; clip bounds from those rows."""
import math

A_LO, A_HI = -3.259132, 2.726343
B = [0.03389494207935385, 2.9279105213630796, -0.777064152213419, 0.2786804839079631, 0.8981479188987385, -1.4456442624016563]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b + B[5] * (math.tanh(ac)))
    return out
