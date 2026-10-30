import sys, hs
for h in sys.argv[1:]:
    if (hs.ROOT / h / "key.npy").exists(): sys.exit(f"{h} already has a key")
    hs.save(h, "key", hs.load(h, "combo"))
