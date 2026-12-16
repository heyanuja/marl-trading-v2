"""Read a local French five-industry CSV archive. Publish summaries only."""

import csv
import hashlib
import io
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .environment.market import Tape

SOURCE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/5_Industry_Portfolios_daily_CSV.zip"
DETAILS = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_5_ind_port.html"
COLUMNS = ("Cnsmr", "Manuf", "HiTec", "Hlth", "Other")


def read_industries(path, *, start=1960, end=2025, steps=96):
    """Return disjoint, end-anchored episodes and their aggregate provenance.

    These are total-return indices built from *daily percent returns*. No
    prices, fills or volume are supplied by the data source. All execution is
    a counterfactual imposed by the simulator.
    """
    if steps < 1 or start > end:
        raise ValueError("Invalid historical window")
    with ZipFile(Path(path)) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError("Expected a single CSV in the source archive")
        raw = archive.read(members[0])
    reader = csv.reader(io.StringIO(raw.decode("latin-1")))
    title = next(reader)[0].strip()
    for row in reader:
        if row and "Average Value Weighted Returns -- Daily" in row[0]:
            break
    header = tuple(s.strip() for s in next(reader, [])[1:])
    if header != COLUMNS:
        raise ValueError("Expected the five value-weighted daily industry portfolios")

    dates, returns = [], []
    last = None
    for row in reader:
        if not row or not row[0].strip():
            break
        stamp = datetime.strptime(row[0].strip(), "%Y%m%d").date()
        if last and stamp <= last:
            raise ValueError("Dates must be unique and strictly increasing")
        last = stamp
        if not start <= stamp.year <= end:
            continue
        if len(row) != len(COLUMNS) + 1:
            raise ValueError("Each session must contain all five returns")
        daily = np.asarray(row[1:], dtype=np.float64)
        if not np.isfinite(daily).all() or (daily <= -99.99).any():
            raise ValueError(f"Invalid or missing portfolio return on {stamp}")
        dates.append(stamp)
        returns.append(daily / 100)

    if len(returns) < steps or dates[0].year != start or dates[-1].year != end:
        raise ValueError("Source does not span the requested test period")
    skip = len(returns) % steps
    changes = np.array(returns[skip:]).reshape(-1, steps, len(COLUMNS)).transpose(1, 0, 2)
    prices = np.empty((steps + 1, *changes.shape[1:]))
    prices[0] = 100
    prices[1:] = 100 * np.cumprod(1 + changes, axis=0)
    meta = {
        "source": DETAILS,
        "vintage": title,
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
        "first_session": dates[skip].isoformat(),
        "last_session": dates[-1].isoformat(),
        "discarded_leading_sessions": skip,
        "blocks": changes.shape[1],
        "steps": steps,
        "industries": list(COLUMNS),
    }
    return Tape(prices, np.ones_like(changes)), meta
