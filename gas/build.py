"""Parse the raw file of the gas-sensor array (UCI 270, Gas Sensor Array Drift at Different Concentrations) into an npz.

Reads the downloaded zip (scripts/fetch_gas_data.sh) in place and checks its SHA-256; writes the 13,910 exposures with their
128 sensor features, gas label, concentration and batch. The output stays local (DATA_NOTICE.md).

Usage: python gas/build.py --zip RAW/gas/gas270.zip --out WORK/gas270.npz
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np

SHA = "98fe3a30981a222dd4518fbcc3dddd45d5c0ce9b03ef6dc6fe5cf7a04cfbff5e"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists(): raise SystemExit(f"{out} exists")
    raw = Path(a.zip).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != SHA: raise SystemExit(f"SHA-256 {sha} differs from {SHA}")
    X, y, conc, batch = [], [], [], []
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for b in range(1, 11):
            for line in z.read(f"batch{b}.dat").decode().splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                c, cc = parts[0].split(";")
                feats = dict(p.split(":") for p in parts[1:])
                assert len(feats) == 128
                X.append([float(feats[str(k)]) for k in range(1, 129)])
                y.append(int(c)); conc.append(float(cc)); batch.append(b)
    X = np.asarray(X); y = np.asarray(y); batch = np.asarray(batch)
    assert np.isfinite(X).all() and X.shape == (13910, 128)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y, conc=np.asarray(conc), batch=batch)
    counts = {int(b): {int(k): int(((batch == b) & (y == k)).sum()) for k in range(1, 7)} for b in range(1, 11)}
    print(json.dumps({"sha256": sha, "n": int(len(y)), "counts": counts}))


if __name__ == "__main__":
    main()
