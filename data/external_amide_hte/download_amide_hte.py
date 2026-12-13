# -*- coding: utf-8 -*-
"""Download the pinned public Amide Coupling HTE dataset (Zhang et al., Chem. Sci. 2025)
and verify its exact Git blob SHA-1 hash before placing it in benchmarks/10_external_amide_hte/data/.
"""
import hashlib
import urllib.request
from pathlib import Path

URL = (
    "https://raw.githubusercontent.com/aichemeco/amide_coupling/"
    "fa29d551e732c22186a158b536d0579cf40cc03a/data/all_HTE_with_condition.csv"
)
EXPECTED_GIT_BLOB_SHA1 = "778db5176ed6a1b3b11cbb80da4eacbd40ea74c5"

def git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()

def main():
    repo_root = Path(__file__).resolve().parents[2]
    dst = repo_root / "benchmarks" / "10_external_amide_hte" / "data" / "all_HTE_with_condition.csv"
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading public Amide HTE dataset from {URL} ...")
    raw = urllib.request.urlopen(URL, timeout=60).read()
    digest = git_blob_sha1(raw)
    if digest != EXPECTED_GIT_BLOB_SHA1:
        raise RuntimeError(f"Git blob SHA-1 mismatch: expected {EXPECTED_GIT_BLOB_SHA1}, got {digest}")
    dst.write_bytes(raw)
    print(f"Verified SHA-1 ({digest}) and saved {len(raw):,} bytes to {dst}")

if __name__ == "__main__":
    main()
