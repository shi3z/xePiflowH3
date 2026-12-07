#!/usr/bin/env python3
"""usage: qual.py REF.mp4 TEST.mp4  -> PSNR (same-seed videos), mean/std"""
import sys, av, numpy as np
def frames(p):
    c = av.open(p); return np.stack([f.to_ndarray(format='rgb24') for f in c.decode(video=0)]).astype(np.float32)
a, b = frames(sys.argv[1]), frames(sys.argv[2])
print("PSNR %.1f dB  mean %.1f/%.1f  std %.1f/%.1f" % (10*np.log10(255**2/((a-b)**2).mean()), a.mean(), b.mean(), a.std(), b.std()))
