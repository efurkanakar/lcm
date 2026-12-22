import json
import threading
from bisect import bisect_left
from functools import reduce
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import astropy.units as u
from astroquery.mast import Catalogs, Observations, Tesscut
from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QMessageBox
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from tess_stars2px import tess_stars2px_function_entry, TESS_Spacecraft_Pointing_Data
import re
from astropy.timeseries import LombScargle, BoxLeastSquares
import numpy as np
from lcm_app.config import load_download_dir

CCD_EDGE_PIXELS = 100
MIN_PERIOD = 0.06
AWS_BUCKET = "https://stpubdata.s3.amazonaws.com/"
AWS_PREFIX = "tess/public/tid/"
MAST_URL = "https://archive.stsci.edu/missions/tess/tid/"
LC_SUFFIX = {120: "s_lc.fits", 20: "a_fast-lc.fits"}
K2_PREFIX = "k2/public/lightcurves/"
K2_CAMPAIGNS = (*range(9), *range(12, 20), 102, 111, 112)  # C10 and C11 are archived in parts, C9 has no light curves
KEPLER_PREFIX = "kepler/public/lightcurves/"
KEPLER_QUARTER_ENDS = (2009131, 2009166, 2009259, 2009350, 2010078, 2010174, 2010265, 2010355, 2011073,
                       2011177, 2011271, 2012004, 2012088, 2012179, 2012277, 2013011, 2013098, 2013131)  # year and day, Q0-Q17
NEXSCI_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
NEXSCI_TARGETS = {"EPIC": ("k2targets", "epic_number"), "KIC": ("keplerstellar", "kepid")}
K2_EARTH_POINT = 8
_download_lock = threading.Lock()
KVW_WINDOW, KVW_SHOULDER, KVW_HALF, KVW_SEARCH = 1.1, 0.55, 0.3, 0.1  # fractions of the eclipse duration
KVW_HALVES = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0)  # KvW half-widths tried, same unit


def kvw(t, f, half, search, step, rms=np.nan):
    """Kwee & van Woerden (1956) minimum time relative to t = 0, with the Deeg (2021) error from the point noise rms."""
    order = np.argsort(t)
    t, f = t[order], f[order]
    ks = np.arange(1, int(half / step) + 1) * step
    trials = np.arange(-search, search, step / 20)
    s = np.array([np.sum((np.interp(T + ks, t, f) - np.interp(T - ks, t, f)) ** 2) for T in trials])
    near = np.abs(trials - trials[np.argmin(s)]) <= step
    a, b, _ = np.polyfit(trials[near], s[near], 2)
    return -b / (2 * a), rms * np.sqrt(2 / a) if a > 0 else np.nan


def eclipse_ephemeris(time, flux):
    """Primary-eclipse T0, period and number of minima used: BLS first guess, then KvW of every eclipse and a linear fit."""
    flux = flux / np.median(flux)
    cadence = np.median(np.diff(time))

    # Coarse BLS on 6-minute bins, then a fine period grid on the full data
    idx = np.round((time - time[0]) / max(cadence, 6 / 1440)).astype(int)
    _, inv, cnt = np.unique(idx, return_inverse=True, return_counts=True)
    coarse = BoxLeastSquares(np.bincount(inv, time) / cnt, np.bincount(inv, flux) / cnt).autopower(
        [0.01, 0.02, 0.04], minimum_period=MIN_PERIOD, maximum_period=np.ptp(time) / 3, frequency_factor=3)
    i = np.argmax(coarse.power)
    fine = BoxLeastSquares(time, flux).power(np.linspace(0.998, 1.002, 801) * coarse.period[i], coarse.duration[i])
    j = np.argmax(fine.power)
    period, t0, dur = fine.period[j], fine.transit_time[j], coarse.duration[i]

    # BLS locks onto half the period when it folds primary and secondary minima together
    half_box = dur / (4 * period)
    ph = ((time - t0) / (2 * period) + 0.25) % 1 - 0.25
    in0, in1 = np.abs(ph) < half_box, np.abs(ph - 0.5) < half_box
    noise = np.std(np.diff(flux)) / np.sqrt(2)  # point-to-point, so the star's own variation does not count
    if abs(flux[in0].mean() - flux[in1].mean()) > 5 * noise * np.sqrt(1 / in0.sum() + 1 / in1.sum()):
        t0 = t0 + period if flux[in1].mean() < flux[in0].mean() else t0
        period *= 2

    dur = eclipse_duration(time, flux, t0, period)
    epoch = np.round((time - t0) / period).astype(int)
    tau = time - (t0 + epoch * period)
    cut, shoulder, half, search = 1.6 * dur, 0.8 * dur, 0.9 * dur, 0.15 * dur
    minima = []
    for e in np.unique(epoch):
        w = (epoch == e) & (np.abs(tau) < cut)
        if min(np.sum(tau[w] < 0), np.sum(tau[w] > 0)) < 0.8 * cut / cadence:
            continue
        sh = w & (np.abs(tau) > shoulder)
        level = np.polyval(np.polyfit(tau[sh], flux[sh], 1), tau[w])
        minima.append((e, kvw(tau[w], flux[w] / level, half, search, cadence)[0]))
    if len(minima) < 3:
        return t0, period, 0

    e, dt = np.array(minima).T
    t_min = t0 + e * period + dt
    keep = np.abs(dt) < 0.9 * search
    if keep.sum() < 3:
        return t0, period, 0
    for _ in range(2):
        period, t0 = np.polyfit(e[keep], t_min[keep], 1)
        resid = t_min - (t0 + e * period)
        keep &= np.abs(resid) < 3 * np.std(resid[keep])
    return t0 + e[keep].min() * period, period, int(keep.sum())


def eclipse_duration(time, flux, t0, period):
    """First-to-last contact duration (days) of the eclipse at t0, from the steepest ingress and egress of the folded curve."""
    width = max(np.median(np.diff(time)) / period, 0.001)
    phase = ((time - t0) / period + 0.5) % 1 - 0.5
    near = np.abs(phase) < 0.25
    bins = np.round(phase[near] / width).astype(int)
    centers, inverse = np.unique(bins, return_inverse=True)
    level = np.array([np.median(flux[near][inverse == i]) for i in range(centers.size)])
    slope = np.gradient(np.convolve(level, np.ones(3) / 3, mode="same"))
    ingress = np.argmin(np.where(centers < 0, slope, np.inf))
    egress = np.argmax(np.where(centers > 0, slope, -np.inf))
    # Walk outwards from the steepest points until the curve has flattened
    first, last = ingress, egress
    while first > 1 and slope[first - 1] < 0.1 * slope[ingress]:
        first -= 1
    while last < centers.size - 2 and slope[last + 1] > 0.1 * slope[egress]:
        last += 1
    return min((centers[last] - centers[first]) * width, 0.3) * period


def eclipse_profile(time, flux, t0, period, epochs, offset, duration):
    """Eclipses of the given epochs around t0 + E * period + offset, divided by a line through their shoulders and
    binned when several are stacked, with the point noise of the shoulders."""
    cadence = np.median(np.diff(time))
    tt, ff = [], []
    for e in epochs:
        tau = time - (t0 + e * period + offset)
        w = np.abs(tau) < KVW_WINDOW * duration
        sh = w & (np.abs(tau) > KVW_SHOULDER * duration)
        tt.append(tau[w])
        ff.append(flux[w] / np.polyval(np.polyfit(tau[sh], flux[sh], 1), tau[w]))
    tt, ff = np.concatenate(tt), np.concatenate(ff)
    if len(epochs) > 1:
        idx = np.round(tt / cadence).astype(int)
        tt, ff = np.array([(tt[idx == i].mean(), ff[idx == i].mean()) for i in np.unique(idx) if np.sum(idx == i) >= 3]).T
    return tt, ff, np.std(np.diff(ff[np.abs(tt) > KVW_SHOULDER * duration])) / np.sqrt(2)


def eclipse_minima(time, flux, t0, period, duration, group=1, half=KVW_HALF):
    """KvW minima (epoch, time, error, eclipses used) at t0 + E * period, one per eclipse or per stack of `group`
    eclipses, the epochs behind each minimum, and (epoch, reason) of every eclipse in the data that was not timed."""
    cadence = np.median(np.diff(time))
    window = KVW_WINDOW * duration
    epoch = np.round((time - t0) / period).astype(int)
    tau = time - (t0 + epoch * period)
    covered = [e for e in np.unique(epoch)
               if min(np.sum((epoch == e) & (tau < 0) & (tau > -window)), np.sum((epoch == e) & (tau > 0) & (tau < window)))
               >= 0.8 * window / cadence]

    # Stacks of consecutive eclipses that do not cross a data gap; short leftovers kept if at least half size
    breaks = list(np.flatnonzero(np.diff(covered) > 5) + 1)
    runs = [covered[a:b] for a, b in zip([0] + breaks, breaks + [len(covered)])]
    stacks = [r[i:i + group] for r in runs for i in range(0, len(r), group) if len(r[i:i + group]) >= group / 2]
    stacked = {e for st in stacks for e in st}
    skipped = [(e, "partial coverage") for e in np.unique(epoch[np.abs(tau) < duration / 2]) if e not in set(covered)]
    skipped += [(e, "too few for a stack") for e in covered if e not in stacked]

    minima, members = [], []
    for s in stacks:
        # Wide search first, then cut again around the measured minimum so an offset ephemeris does not tilt the shoulders
        offset = 0.0
        for search in (3 * KVW_SEARCH * duration, KVW_SEARCH * duration):
            tt, ff, rms = eclipse_profile(time, flux, t0, period, s, offset, duration)
            dt, err = kvw(tt, ff, half * duration, search, cadence, rms)
            if not (np.isfinite(err) and abs(dt) < search):
                skipped += [(e, "KvW failed") for e in s]
                break
            offset += dt
        else:
            e_ref = s[len(s) // 2]
            minima.append((e_ref, t0 + e_ref * period + offset, err, len(s)))
            members.append(s)
    return np.array(minima).reshape(-1, 4), members, sorted(skipped)


def best_kvw_half(results):
    """Index into KVW_HALVES with the smallest O-C scatter, or None below four minima; `results` holds, per sector,
    the minima at every half-width, and each sector gets its own linear ephemeris."""
    resid, dof = [[] for _ in KVW_HALVES], 0
    for per_half in results:
        common = reduce(np.intersect1d, [m[:, 0] for m in per_half])
        if common.size < 3:
            continue
        dof += common.size - 2
        for r, m in zip(resid, per_half):
            t = m[np.isin(m[:, 0], common), 1]
            r.append(t - np.polyval(np.polyfit(common, t, 1), common))
    if dof < 2:
        return None
    return int(np.argmin([np.mean(np.concatenate(r) ** 2) for r in resid]))


def sinusoid_ephemeris(time, flux):
    """Time of minimum and period of the strongest sinusoid, e.g. a reflection effect."""
    ls = LombScargle(time, flux)
    freq, power = ls.autopower(minimum_frequency=3 / np.ptp(time), maximum_frequency=1 / MIN_PERIOD)
    f = freq[np.argmax(power)]
    grid = np.linspace(time[0], time[0] + 1 / f, 1000)
    return grid[np.argmin(ls.model(grid, f))], 1 / f


def resolve_coordinates(star_name):
    """Star name -> SkyCoord via MAST, cached across sessions because resolving takes about a second."""
    settings = QSettings("lcm", "lcm")
    cache = json.loads(settings.value("star_coordinates", "{}"))
    key = star_name.strip().lower()
    if key not in cache:
        coord = Observations.resolve_object(star_name)
        cache[key] = [coord.ra.deg, coord.dec.deg]
        settings.setValue("star_coordinates", json.dumps(cache))
    return SkyCoord(*cache[key], unit="deg")


def resolve_tic(star_name):
    """Star name -> TIC ID, cached across sessions because the catalogue query takes several seconds."""
    match = re.fullmatch(r"TIC\s*(\d+)", star_name.strip(), re.IGNORECASE)
    if match:
        return int(match.group(1))
    settings = QSettings("lcm", "lcm")
    cache = json.loads(settings.value("star_tic", "{}"))
    key = star_name.strip().lower()
    if key not in cache:
        found = Catalogs.query_region(resolve_coordinates(star_name), radius=5 * u.arcsec, catalog="TIC")
        found = found[~np.isin(found["disposition"].filled(""), ["DUPLICATE", "ARTIFACT"])]
        if len(found) == 0:
            raise ValueError(f"No TIC star found at the position of {star_name}.")
        cache[key] = int(found[np.argmin(found["dstArcSec"])]["ID"])
        settings.setValue("star_tic", json.dumps(cache))
    return cache[key]


def list_spoc_files(tic, sector):
    """Base URL and file names of the SPOC products of one target in one sector."""
    tid = f"{tic:016d}"
    folder = f"s{sector:04d}/{tid[:4]}/{tid[4:8]}/{tid[8:12]}/{tid[12:]}/"
    listing = requests.get(AWS_BUCKET, params={"list-type": 2, "prefix": AWS_PREFIX + folder}, timeout=30).text
    names = re.findall(r"/([^/<]+)</Key>", listing)
    if names:
        return AWS_BUCKET + AWS_PREFIX + folder, names
    # new sectors reach AWS later than MAST
    response = requests.get(MAST_URL + folder, timeout=30)
    return MAST_URL + folder, re.findall(r'href="(tess[^"/]+)"', response.text) if response.ok else []


def spoc_cadences(tic, sectors):
    """Sector -> exposure times (s) with a SPOC light curve, or None where the archive could not be reached."""
    def cadences(sector):
        try:
            names = list_spoc_files(tic, sector)[1]
        except requests.RequestException:
            return None
        return [exptime for exptime, suffix in LC_SUFFIX.items() if any(n.endswith("-" + suffix) for n in names)]

    with ThreadPoolExecutor(8) as pool:
        return dict(zip(sectors, pool.map(cadences, sectors)))


def download_file(url, target):
    """Download to a temporary name first, so an interrupted download never looks complete."""
    response = requests.get(url, timeout=300)
    response.raise_for_status()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    partial.write_bytes(response.content)
    partial.replace(target)


def fetch_spoc_lightcurve(tic, sector, exptime):
    """Local path of a SPOC light curve: from disk if downloaded before, else from the AWS mirror, else from MAST."""
    suffix = LC_SUFFIX[exptime]
    cache_dir = (load_download_dir() or Path.cwd()) / "mastDownload" / "TESS"
    with _download_lock:
        local = sorted(cache_dir.glob(f"*/tess*-s{sector:04d}-{tic:016d}-*-{suffix}"))
        if local:
            return local[-1]

        base, names = list_spoc_files(tic, sector)
        names = [n for n in names if n.endswith("-" + suffix)]
        if not names:
            return None

        name = sorted(names)[-1]
        target = cache_dir / re.sub(r"[-_]lc\.fits$", "", name) / name
        download_file(base + name, target)
        return target


def resolve_kepler_id(star_name, catalog):
    """Star name -> "EPIC" (K2) or "KIC" (Kepler) ID of the nearest target, cached across sessions; None without one."""
    match = re.fullmatch(catalog + r"\s*(\d+)", star_name.strip(), re.IGNORECASE)
    if match:
        return int(match.group(1))
    settings = QSettings("lcm", "lcm")
    setting = f"star_{catalog.lower()}"
    cache = json.loads(settings.value(setting, "{}"))
    key = star_name.strip().lower()
    if key not in cache:
        coord = resolve_coordinates(star_name)
        ra, dec, box = coord.ra.deg, coord.dec.deg, 10 / 3600
        ra_box = box / np.cos(coord.dec.rad)
        table, column = NEXSCI_TARGETS[catalog]
        response = requests.get(NEXSCI_URL, timeout=30, params={
            "format": "json",
            "query": f"select {column},ra,dec from {table} where ra between {ra - ra_box:.6f} and {ra + ra_box:.6f} "
                     f"and dec between {dec - box:.6f} and {dec + box:.6f}"})
        response.raise_for_status()
        found = response.json()
        if not found:
            return None
        nearest = min(found, key=lambda r: coord.separation(SkyCoord(r["ra"], r["dec"], unit="deg")))
        cache[key] = int(nearest[column])
        settings.setValue(setting, json.dumps(cache))
    return cache[key]


def k2_key(epic, campaign):
    """Archive key of a K2 light curve, up to the cadence suffix."""
    return (f"{K2_PREFIX}c{campaign}/{epic // 100000 * 100000}/{epic % 100000 // 1000 * 1000:05d}/"
            f"ktwo{epic:09d}-c{campaign:02d}_")


def list_k2_lightcurves(epic):
    """Available K2 light curves of one target as sorted (cadence, campaign) pairs, cadence being "slc" or "llc"."""
    def cadences(campaign):
        response = requests.get(AWS_BUCKET, params={"list-type": 2, "prefix": k2_key(epic, campaign)}, timeout=30)
        response.raise_for_status()
        return [(cadence, campaign) for cadence in re.findall(r"_([sl]lc)\.fits</Key>", response.text)]

    with ThreadPoolExecutor(8) as pool:
        return sorted(sum(pool.map(cadences, K2_CAMPAIGNS), []))


def fetch_k2_lightcurve(epic, campaign, cadence):
    """Local path of a K2 light curve: from disk if downloaded before, else from the AWS mirror."""
    key = k2_key(epic, campaign) + f"{cadence}.fits"
    name = key.rsplit("/", 1)[1]
    cache_dir = (load_download_dir() or Path.cwd()) / "mastDownload" / "K2"
    target = cache_dir / name.replace("lc.fits", "c") / name
    if not target.exists():
        download_file(AWS_BUCKET + key, target)
    return target


def list_kepler_lightcurves(kic):
    """Archive keys of a target's Kepler light curves by (cadence, quarter); short cadence has several per quarter."""
    folder = f"{KEPLER_PREFIX}{kic // 100000:04d}/{kic:09d}/"
    response = requests.get(AWS_BUCKET, params={"list-type": 2, "prefix": folder}, timeout=30)
    response.raise_for_status()
    files = {}
    for key, day, cadence in re.findall(r"<Key>([^<]+-(\d{7})\d+_([sl]lc)\.fits)</Key>", response.text):
        files.setdefault((cadence, bisect_left(KEPLER_QUARTER_ENDS, int(day))), []).append(key)
    return files


def fetch_kepler_lightcurve(key):
    """Local path of a Kepler light curve: from disk if downloaded before, else from the AWS mirror."""
    name = key.rsplit("/", 1)[1]
    cache_dir = (load_download_dir() or Path.cwd()) / "mastDownload" / "Kepler"
    target = next(cache_dir.glob(f"*/{name}"), cache_dir / name.split("-")[0] / name)
    if not target.exists():
        download_file(AWS_BUCKET + key, target)
    return target


def tess_point_sectors(coord):
    """Sector -> (mid-point datetime, camera, CCD, near CCD edge) for every past and planned sector at a position."""
    _, _, _, sectors, cams, ccds, cols, rows, _ = tess_stars2px_function_entry(0, coord.ra.deg, coord.dec.deg)
    pointing = TESS_Spacecraft_Pointing_Data()
    mid = dict(zip(pointing.sectors, Time(pointing.midtimes, format="jd").datetime))
    # Science pixels span columns 45-2092 and rows 1-2048; sectors >= 1000 are special pointings
    return {
        int(s): (mid[s], int(cam), int(ccd), min(col - 45, 2092 - col, row - 1, 2048 - row) < CCD_EDGE_PIXELS)
        for s, cam, ccd, col, row in zip(sectors, cams, ccds, cols, rows) if 0 < s < 1000
    }

def get_tess_sector_data(star_name):
    query_result = Observations.query_criteria(obs_collection="TESS", objectname=star_name, dataproduct_type=["timeseries", "image"], radius=0)

    lc_data = []
    ffi_data = []

    for i in query_result:
        if i["dataproduct_type"] == "timeseries":
            if i['dataURL'][-9:-5] == "s_lc" or i['dataURL'][-12:-5] == "fast-lc":
                lc_data.append([i["sequence_number"], i["t_exptime"]])
        elif i["dataproduct_type"] == "image":
            if i["target_name"] == "TESS FFI":
                ffi_data.append([i["sequence_number"], "FFI", round(i["t_exptime"], 1)])

    lc_data.sort(key=lambda x: (x[0], x[1]))
    ffi_data.sort(key=lambda x: (x[0], x[2]))

    return lc_data, ffi_data

def search_tess_sector(star_name):
    star_name = star_name.strip()
    if not star_name:
        return "Please enter a star name.", [], {}, {}

    try:
        coord = resolve_coordinates(star_name)
        query_result = Tesscut.get_sectors(coordinates=coord)
    except Exception as e:
        return f"Error querying TESS sectors: {e}", [], {}, {}

    if len(query_result) == 0:
        return f"No TESS observations found for star: {star_name}", [], {}, {}

    sector_numbers = []
    for sector in query_result['sectorName']:
        parts = sector.split('-')
        if len(parts) > 1:
            try:
                sector_number = int(re.findall(r'\d+', parts[1])[0])
                sector_numbers.append(sector_number)
            except (ValueError, IndexError):
                continue

    sector_numbers = sorted(sector_numbers)
    sectors_text = "<br>".join(map(str, sector_numbers))

    message = (
        f"<div style='text-align: center;'>"
        f"TESS observations for {star_name} found in sectors:<br><br>{sectors_text}</div>"
    )

    return message, sector_numbers, tess_point_sectors(coord), spoc_cadences(resolve_tic(star_name), sector_numbers)

def tess_analysis(star_name, sector, exptime, flux_type, parent=None, apply_filter=True):
    try:
        # Query TESS data
        query = Observations.query_criteria(obs_collection="TESS",
                                            objectname=star_name,
                                            dataproduct_type="timeseries",
                                            sequence_number=sector,
                                            radius=0)
        if len(query) == 0:
            QMessageBox.warning(parent, "Warning", f"No data found for {star_name} in sector {sector}.")
            return None, None, None, None

        product_type = "LC" if exptime == 120 else "FAST-LC"
        products = Observations.get_product_list(query)
        filtered = Observations.filter_products(products, productSubGroupDescription=product_type)
        if len(filtered) == 0:
            QMessageBox.warning(parent, "Warning", f"No {product_type} data found for {star_name} in sector {sector}.")
            return None, None, None, None

        download_table = Observations.download_products(filtered, mrp_only=True)
        path = download_table["Local Path"][0]
        hdul = fits.open(path)

        time = hdul[1].data["TIME"]
        flux = hdul[1].data[flux_type]
        flux_err = hdul[1].data[f"{flux_type}_ERR"]
        quality = hdul[1].data["QUALITY"]

        if apply_filter:
            mask = (quality == 0) & ~np.isnan(time) & ~np.isnan(flux) & ~np.isnan(flux_err)

        else:
            mask = ~np.isnan(time) & ~np.isnan(flux) & ~np.isnan(flux_err)


        time, flux, flux_err, quality = time[mask], flux[mask], flux_err[mask], quality[mask]

        parent.time, parent.flux, parent.flux_err = time, flux, flux_err
        parent.canvas.figure.clear()
        ax_query = parent.canvas.figure.add_subplot(111)
        ax_query.errorbar(time, flux, yerr=flux_err, fmt=".", color="dodgerblue", markersize=5, capsize=1,
                          elinewidth=1.5, ls="none")
        ax_query.set_ylabel("Flux ($electrons^{-1}$)")
        ax_query.set_xlabel("Time - 2457000 ($day$)")
        ax_query.set_title(f"{flux_type.replace('_', ' ')} Light Curve", fontstyle="italic")
        parent.canvas.draw()

        parent.canvas_outliers.figure.clear()
        ax_outliers = parent.canvas_outliers.figure.add_subplot(111)
        ax_outliers.errorbar(time, flux, yerr=flux_err, fmt=".", color="dodgerblue",
                             markersize=5, capsize=1, elinewidth=1.5, ls="none")
        ax_outliers.set_ylabel("Flux ($electrons^{-1}$)")
        ax_outliers.set_xlabel("Time - 2457000 ($day$)")
        ax_outliers.set_title(f"{flux_type.replace('_', ' ')} Light Curve", fontstyle="italic")
        parent.canvas_outliers.draw()

        parent.canvas_detrending.figure.clear()
        ax_detrending = parent.canvas_detrending.figure.add_subplot(111)
        ax_detrending.errorbar(time, flux, yerr=flux_err, fmt=".", color="dodgerblue",
                               markersize=5, capsize=1, elinewidth=1.5, ls="none")
        ax_detrending.set_ylabel("Flux ($electrons^{-1}$)")
        ax_detrending.set_xlabel("Time - 2457000 ($day$)")
        ax_detrending.set_title(f"{flux_type.replace('_', ' ')} Light Curve", fontstyle="italic")
        parent.canvas_detrending.draw()

        return time, flux, flux_err, quality

    except Exception as e:
        QMessageBox.critical(parent, "Error", f"An error occurred while downloading and plotting data: {e}")
        return None, None, None, None

def phase_fold_manually(time, flux, flux_err, t0, period, canvas):

    median_flux = np.median(flux)
    flux = flux / median_flux
    if flux_err is not None:
        flux_err = flux_err / median_flux

    phase = ((time - t0) / period) % 1

    extended_phase = np.concatenate([phase, phase + 1])
    extended_flux = np.concatenate([flux, flux])
    extended_flux_err = np.concatenate([flux_err, flux_err])


    canvas.figure.clear()
    ax = canvas.figure.add_subplot(111)
    ax.errorbar(extended_phase, extended_flux, yerr=extended_flux_err, fmt='.',
                color="dodgerblue", markersize=5, capsize=1, elinewidth=1.5)
    ax.axvline(1, color='g', linestyle='--', label='Phase 1')
    ax.set_xlabel('Phase')
    ax.set_ylabel('Normalized Flux')
    ax.set_title('Phase-Folded Light Curve')
    ax.set_xlim(0.2, 1.2)
    ax.legend()
    canvas.draw()

    return extended_phase, extended_flux, extended_flux_err

def download_tess_lightcurve(star_name, sector, exptime, flux_type,
                             apply_filter=True):
    path = fetch_spoc_lightcurve(resolve_tic(star_name), sector, exptime)
    if path is None:
        return None, None, None, None
    with fits.open(path) as hdul:
        time = hdul[1].data["TIME"]
        flux = hdul[1].data[flux_type]
        flux_err = hdul[1].data[f"{flux_type}_ERR"]
        quality = hdul[1].data["QUALITY"]

    if apply_filter:
        mask = (quality == 0) & np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err)
    else:
        mask = np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err)

    return time[mask], flux[mask], flux_err[mask], quality[mask]
