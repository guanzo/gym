import sys, hs
for h in sys.argv[1:]: hs.save(h, "key", hs.load(h, "combo"))
