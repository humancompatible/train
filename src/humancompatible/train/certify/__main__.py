"""Check a stored certificate: python -m humancompatible.train.certify certificate.npz [arb|fast]"""
import json
import sys

from . import interval as ia
from .certificate import Certificate
from .checker import check, upper_bound

if len(sys.argv) < 2:
    sys.exit(__doc__)
cert = Certificate.load(sys.argv[1])
act = cert.spec["act"]
mode = sys.argv[2] if len(sys.argv) > 2 else ("arb" if (act != "relu" and ia.have_arb()) else "fast")
res = check(cert, mode=mode)
print(json.dumps(res, indent=1))
U = upper_bound(cert.problem(), cert.theta, mode=mode)
print(f"claimed lower bound {cert.beta:.8f}; checked lower bound {res['beta']:.8f}")
print(f"claimed upper bound {cert.upper:.8f}; checked upper bound {U:.8f}")
if not res["rigorous"]:
    print("the activation was enclosed without ball arithmetic: the bounds are not rigorous")
