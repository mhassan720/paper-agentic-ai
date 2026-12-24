#!/usr/bin/env python3
"""Downloads the public vulnerability intelligence of Section 6.2.1 from its publishers.

    python scripts/download_data.py DIRECTORY              # full download
    python scripts/download_data.py DIRECTORY --update     # NVD changes since the last run

The NVD feeds are verified against the SHA-256 that the NVD publishes. At the end the script
prints the `raw` block for configs/paths.yaml. NVD, EPSS and KEV change every day, so a corpus
built today differs from one built on another date; `hiervulex prepare` records the hash of
every file it reads.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

NVD_FEED = "https://nvd.nist.gov/feeds/json/cve/2.0/nvdcve-2.0-{year}"
NVD_API = "https://services.nvd.nist.gov/rest/json/cves/2.0"
EPSS = "https://epss.empiricalsecurity.com/epss_scores-{day}.csv.gz"
SINGLE_FILES = {                        # entry of paths.yaml: file name, then the addresses to try in order
    "kev_json": ("known_exploited_vulnerabilities.json",
                 "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json",
                 "https://raw.githubusercontent.com/cisagov/kev-data/develop/known_exploited_vulnerabilities.json"),
    "exploitdb_csv": ("files_exploits.csv",
                      "https://gitlab.com/exploit-database/exploitdb/-/raw/main/files_exploits.csv"),
    "cwe_xml": ("cwec_latest.xml.zip", "https://cwe.mitre.org/data/xml/cwec_latest.xml.zip"),
    "capec_file": ("capec_latest.xml", "https://capec.mitre.org/data/xml/capec_latest.xml"),
    "attack_stix": ("enterprise-attack.json", "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
                                              "master/enterprise-attack/enterprise-attack.json"),
}
MAX_RANGE = timedelta(days=120)         # longest period the NVD API accepts in one query
STATE = "nvd_state.json"

session = requests.Session()
session.headers["User-Agent"] = "hiervulex-data-downloader"


class Unavailable(Exception):
    pass


def request(url: str, attempts: int = 5, **options) -> requests.Response:
    """GET with retries on transient errors and on the NVD rate limit."""
    for attempt in range(attempts):
        try:
            response = session.get(url, timeout=(30, 300), **options)
            if response.status_code not in (403, 429, 500, 502, 503, 504):
                response.raise_for_status()
                return response
            problem = f"HTTP {response.status_code}"
        except (requests.ConnectionError, requests.Timeout) as error:
            problem = str(error)
        if attempt < attempts - 1:
            time.sleep(6 * 2 ** attempt)
    raise Unavailable(f"could not download {url}: {problem}")


def save(target: Path, *urls: str) -> Path:
    partial = target.with_name(target.name + ".partial")
    for url in urls:
        print(f"  {target.name} <- {url}", flush=True)
        last = url == urls[-1]
        try:
            with request(url, attempts=5 if last else 1, stream=True) as response, open(partial, "wb") as handle:
                for block in response.iter_content(1 << 20):
                    handle.write(block)
        except (Unavailable, requests.RequestException) as error:
            if last:
                raise
            print(f"    {error}; trying the next address")
            continue
        partial.replace(target)
        break
    return target


def download_nvd(directory: Path, years: range) -> None:
    started = datetime.now(timezone.utc)
    for year in years:
        base = NVD_FEED.format(year=year)
        expected = re.search(r"^sha256:([0-9A-Fa-f]{64})", request(base + ".meta").text, re.M)
        if not expected:
            raise SystemExit(f"{base}.meta contains no checksum")
        target = directory / f"nvdcve-2.0-{year}.json.gz"
        for _ in range(2):              # the feed can be replaced between the two requests
            save(target, base + ".json.gz")
            with gzip.open(target) as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest() if sys.version_info >= (3, 11) \
                    else hashlib.sha256(handle.read()).hexdigest()
            if digest == expected[1].lower():
                break
            expected = re.search(r"^sha256:([0-9A-Fa-f]{64})", request(base + ".meta").text, re.M)
        else:
            target.unlink()
            raise SystemExit(f"checksum mismatch for {target.name}")
    write_state(directory, started)


def write_state(directory: Path, moment: datetime) -> None:
    (directory.parent / STATE).write_text(json.dumps({"complete_until": moment.isoformat()}) + "\n")


def modified_since(start: datetime, end: datetime):
    """CVE objects modified in a period, from the NVD API."""
    key = os.environ.get("NVD_API_KEY")
    headers = {"apiKey": key} if key else {}
    pause = 0.6 if key else 6.0         # published rate limits: 50 or 5 requests in 30 seconds
    while start < end:
        stop, index, total = min(end, start + MAX_RANGE), 0, 1
        while index < total:
            page = request(NVD_API, headers=headers, params={
                "lastModStartDate": start.isoformat(timespec="milliseconds"),
                "lastModEndDate": stop.isoformat(timespec="milliseconds"), "startIndex": index}).json()
            total, index = page["totalResults"], index + page["resultsPerPage"]
            yield from page["vulnerabilities"]
            time.sleep(pause)
        start = stop


def update_nvd(directory: Path, years: range) -> None:
    """Applies the changes since the last run to the yearly files."""
    state = directory.parent / STATE
    if not state.is_file():
        raise SystemExit(f"{state} does not exist; run a full download first")
    start = datetime.fromisoformat(json.loads(state.read_text())["complete_until"])
    end = datetime.now(timezone.utc)
    changes: dict[int, dict[str, dict]] = {}
    for item in modified_since(start, end):
        identifier = item["cve"]["id"]
        # like the feeds, which keep everything up to 2002 in one file
        changes.setdefault(max(int(identifier.split("-")[1]), 2002), {})[identifier] = item
    for year in sorted(set(changes) & set(years)):
        target = directory / f"nvdcve-2.0-{year}.json.gz"
        with gzip.open(target, "rt", encoding="utf-8") as handle:
            content = json.load(handle)
        merged = {v["cve"]["id"]: v for v in content["vulnerabilities"]} | changes[year]
        content.update(vulnerabilities=list(merged.values()), totalResults=len(merged),
                       timestamp=end.isoformat(timespec="milliseconds"))
        partial = target.with_name(target.name + ".partial")
        with gzip.open(partial, "wt", encoding="utf-8") as handle:
            json.dump(content, handle)
        partial.replace(target)
        print(f"  {target.name}: {len(changes[year])} records updated")
    write_state(directory, end)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--update", action="store_true", help="only fetch NVD changes, through the API")
    parser.add_argument("--first-year", type=int, default=2019)
    parser.add_argument("--last-year", type=int, default=2025, help="includes the out-of-time year")
    parser.add_argument("--epss-date", type=date.fromisoformat, default=date(2024, 12, 31),
                        help="EPSS file of the corpus (default: %(default)s)")
    parser.add_argument("--epss-out-of-time-date", type=date.fromisoformat, default=date(2025, 12, 31),
                        help="EPSS file of the out-of-time records (default: %(default)s)")
    args = parser.parse_args()

    root = args.directory.resolve()
    nvd = root / "nvd"
    nvd.mkdir(parents=True, exist_ok=True)
    years = range(args.first_year, args.last_year + 1)
    if args.update:
        update_nvd(nvd, years)
        return
    paths = {"nvd_dir": nvd}
    print("National Vulnerability Database")
    download_nvd(nvd, years)
    print("EPSS, KEV, Exploit Database, CWE, CAPEC, ATT&CK")
    for key, day in (("epss_csv", args.epss_date), ("epss_out_of_time_csv", args.epss_out_of_time_date)):
        paths[key] = save(root / f"epss_scores-{day}.csv.gz", EPSS.format(day=day))
    for key, (name, *urls) in SINGLE_FILES.items():
        paths[key] = save(root / name, *urls)
    print("\nEnter these values in configs/paths.yaml:\n\nraw:")
    for key, path in paths.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    try:
        main()
    except (Unavailable, requests.RequestException) as error:
        sys.exit(f"error: {error}")
