"""Write candidate astrometry in ADES PSV, the Minor Planet Center's preferred format.

Before submitting anything to the MPC:
- confirm the candidate is not a known object (archive.known_objects),
- confirm it on another night or in independent data,
- read the MPC's current rules on discovery credit for archival data,
  since credit may go to the observing site rather than to the person
  who found the object in the images.
"""

from __future__ import annotations

from astropy.time import Time


def ades_psv(
    tracks: list[list[tuple[float, float, float, float | None]]],
    mpc_code: str,
    submitter: str,
    observers: str,
    measurers: str,
    telescope: str,
    band: str = "r",
    ast_cat: str = "Gaia3",
) -> str:
    """Each track is a list of (jd, ra_deg, dec_deg, mag or None). One trkSub per track."""
    lines = [
        "# version=2017",
        "# observatory",
        f"! mpcCode {mpc_code}",
        "# submitter",
        f"! name {submitter}",
        "# observers",
        f"! name {observers}",
        "# measurers",
        f"! name {measurers}",
        "# telescope",
        f"! design {telescope}",
        "permID|provID|trkSub |mode|stn |obsTime                 |ra         |dec        |astCat|mag  |band",
    ]
    for k, track in enumerate(tracks):
        trk = f"ah{k:05d}"
        for jd, ra, dec, mag in track:
            t = Time(jd, format="jd", scale="utc").isot[:23] + "Z"
            m = f"{mag:5.2f}" if mag is not None else "     "
            lines.append(f"      |      |{trk:7s}|CCD |{mpc_code:4s}|{t:24s}|{ra:11.7f}|{dec:+11.7f}|{ast_cat:6s}|{m}|{band}")
    return "\n".join(lines) + "\n"
