"""Real-data I/O: ZTF science images from IRSA and known-object checks via SkyBoT.

STATUS: written against the documented IRSA and IMCCE interfaces but not yet
run against the live services. Expect to fix small details on first use.

ZTF images: https://irsa.ipac.caltech.edu/docs/program_interface/ztf_api.html
SkyBoT:     https://ssp.imcce.fr/webservices/skybot/

Requires the optional extras: pip install -e ".[real]"
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

IRSA_SEARCH = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
IRSA_DATA = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci"
SKYBOT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
ZTF_MPC_CODE = "I41"  # Palomar Mountain, Zwicky Transient Facility


def _get(url: str, timeout: int = 120) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def query_ztf(ra: float, dec: float, jd_start: float, jd_end: float, filtercode: str = "zr") -> list[dict]:
    """Science-image metadata rows covering (ra, dec) between two Julian dates."""
    where = f"obsjd>{jd_start} AND obsjd<{jd_end} AND filtercode='{filtercode}'"
    q = urllib.parse.urlencode({"POS": f"{ra},{dec}", "ct": "csv", "WHERE": where})
    for attempt in range(4):
        text = _get(f"{IRSA_SEARCH}?{q}").decode()
        # On failure IRSA answers with a VOTable error document instead of CSV.
        if not text.lstrip().startswith("<"):
            break
        m = re.search(r'QUERY_STATUS" value="ERROR">(.*?)</INFO>', text, re.S)
        msg = m.group(1).strip() if m else text[:300]
        if attempt == 3:
            raise RuntimeError(f"IRSA ZTF search failed: {msg}")
        time.sleep(5 * 2**attempt)
    rows = list(csv.DictReader(io.StringIO(text)))
    return sorted(rows, key=lambda r: float(r["obsjd"]))


def ztf_image_url(row: dict, ra: float | None = None, dec: float | None = None, size_arcsec: float = 600) -> str:
    """URL of a ZTF science image, optionally as a cutout around (ra, dec)."""
    ffd = row["filefracday"]
    url = (
        f"{IRSA_DATA}/{ffd[:4]}/{ffd[4:8]}/{ffd[8:]}/"
        f"ztf_{ffd}_{int(row['field']):06d}_{row['filtercode']}_c{int(row['ccdid']):02d}_"
        f"{row['imgtypecode']}_q{row['qid']}_sciimg.fits"
    )
    if ra is not None and dec is not None:
        url += f"?center={ra},{dec}&size={size_arcsec}arcsec&gzip=false"
    return url


def download_sequence(
    ra: float, dec: float, jd_start: float, jd_end: float, cache: str | Path = "data/ztf", size_arcsec: float = 600, filtercode: str = "zr"
):
    """Download cutouts and reproject them onto the first frame's pixel grid.

    Returns (frames (T,H,W), times in hours since the first frame, WCS of the grid).
    Keep only frames from one field/ccd/quadrant so the PSF and noise are comparable.
    """
    from astropy.io import fits
    from astropy.wcs import WCS
    from reproject import reproject_interp

    rows = query_ztf(ra, dec, jd_start, jd_end, filtercode)
    if not rows:
        raise RuntimeError("no ZTF images found for that position and time range")
    key = (rows[0]["field"], rows[0]["ccdid"], rows[0]["qid"])
    rows = [r for r in rows if (r["field"], r["ccdid"], r["qid"]) == key]

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    frames, jds, ref_wcs, ref_shape = [], [], None, None
    for r in rows:
        path = cache / f"{r['filefracday']}_{key[0]}_{key[1]}_{key[2]}.fits"
        if not path.exists():
            path.write_bytes(_get(ztf_image_url(r, ra, dec, size_arcsec)))
        with fits.open(path) as h:
            data, hdr = h[0].data.astype(np.float32), h[0].header
        w = WCS(hdr)
        if ref_wcs is None:
            ref_wcs, ref_shape = w, data.shape
            frames.append(data)
        else:
            arr, _ = reproject_interp((data, w), ref_wcs, shape_out=ref_shape)
            frames.append(np.nan_to_num(arr, nan=np.nanmedian(arr)).astype(np.float32))
        jds.append(float(r["obsjd"]))
    jds = np.array(jds)
    return np.stack(frames), (jds - jds[0]) * 24.0, ref_wcs, jds


def known_objects(ra: float, dec: float, jd: float, radius_deg: float = 0.1, mpc_code: str = ZTF_MPC_CODE) -> list[dict]:
    """Known solar-system objects in a cone at a given epoch (IMCCE SkyBoT)."""
    q = urllib.parse.urlencode(
        {"-ep": jd, "-ra": ra, "-dec": dec, "-rd": radius_deg, "-mime": "json", "-output": "basic", "-loc": mpc_code}
    )
    data = json.loads(_get(f"{SKYBOT}?{q}"))
    return data if isinstance(data, list) else data.get("data", [])
