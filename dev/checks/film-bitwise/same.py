"""Are two files written by dump.py or jobs.py the same to the last bit? Ends with 1 if not.
Call: python same.py <a.pt> <b.pt>  (only files you made yourself: they are pickles).
Needs: numpy and torch."""
import pickle, sys
import numpy as np
import torch
if len(sys.argv) != 3:
    raise SystemExit(__doc__)
a, b = (pickle.load(open(p, "rb")) for p in sys.argv[1:3])
counts, wrong = dict(tensors=0, numbers=0, texts=0), []
def look(x, y, where):
    if type(x) is not type(y):
        return wrong.append((where, type(x), type(y)))
    if isinstance(x, dict):
        if list(x) != list(y): wrong.append((where, sorted(set(x) ^ set(y)) or "order"))
        for k in x.keys() & y.keys(): look(x[k], y[k], f"{where}/{k}")
    elif isinstance(x, list):
        if len(x) != len(y): wrong.append((where, len(x), len(y)))
        for k, (u, v) in enumerate(zip(x, y)): look(u, v, f"{where}[{k}]")
    elif isinstance(x, (torch.Tensor, np.ndarray)):
        counts["tensors"] += 1
        x, y = (torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) and v.dtype.kind in "fiub" else v for v in (x, y))
        same = torch.equal(torch.nan_to_num(x, nan=1.23e30), torch.nan_to_num(y, nan=1.23e30)) and x.dtype == y.dtype if isinstance(x, torch.Tensor) else np.array_equal(x, y)
        if not same: wrong.append((where, "differs", float((x.double()-y.double()).abs().nan_to_num().max()) if x.shape == y.shape else (x.shape, y.shape)))
    else:
        counts["texts" if isinstance(x, str) else "numbers"] += 1
        if x != y and not (x != x and y != y): wrong.append((where, x, y))
look(a, b, "")
print(counts, "parts:", len(a), "| different:", len(wrong))
for row in wrong[:25]: print(row)
sys.exit(bool(wrong))
