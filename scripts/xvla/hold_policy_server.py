# Null-policy control: always returns the current TCP pose as every target (same protocol as the policy servers).
import sys, time
import numpy as np
from multiprocessing.connection import Listener
L = Listener(("localhost", int(sys.argv[1])), authkey=b"entry-vla-xvla")
print("server ready", flush=True)
while True:
    c = L.accept()
    try:
        while True:
            try:
                r = c.recv()
            except EOFError:
                break
            p = np.asarray(r["proprio"], np.float32)
            c.send({"actions": np.repeat(p[None], 30, 0), "latency_s": 0.0})
    finally:
        c.close()
