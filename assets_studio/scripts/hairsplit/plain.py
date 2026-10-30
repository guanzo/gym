import sys, numpy as np, hs
for h in sys.argv[1:]: hs.save(h, "plain", np.zeros(len(hs.mesh(h).faces)))
