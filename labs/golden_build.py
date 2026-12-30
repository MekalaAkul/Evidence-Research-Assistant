"""Phase E: build the saved corpus for the golden set. Network, no credits (our own safe fetcher; robots.txt is obeyed).

    uv run python labs/golden_build.py --go

For every page in PAGES: fetch it, keep the raw HTML (gzip, so the section-filter ablation can re-extract it), keep the extracted
text (`pages/<id>.md`, what the labels point into) and record where it came from in `pages.json`. Pages that cannot be fetched are
reported and skipped: we never work around a block (no fake browser identity). Wikipedia answers us with 403 and robots.txt
disallows /w/, so it is not in the corpus; every page here is a US federal government work (public domain, 17 U.S.C. 105).
Third-party images or quotations on such pages are not ours to relicense, but only the text is stored.
"""
import argparse
import gzip
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from research_assistant.config import get_settings  # noqa: E402
from research_assistant.web.extract import ExtractedDoc, extract_document  # noqa: E402
from research_assistant.web.fetch import FetchResult, SafeFetcher  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "golden_pages"
LICENCE = "US federal government work: public domain (17 U.S.C. 105); third-party images or quotations are not covered"

PAGES = {
    "mars": "https://science.nasa.gov/mars/facts/",
    "moon": "https://science.nasa.gov/moon/facts/",
    "jupiter": "https://science.nasa.gov/jupiter/jupiter-facts/",
    "saturn": "https://science.nasa.gov/saturn/facts/",
    "apollo11": "https://www.nasa.gov/mission/apollo-11/",
    "apollo13": "https://www.nasa.gov/history/apollo-13/",
    "tb": "https://www.cdc.gov/tb/about/index.html",
    "polio": "https://www.cdc.gov/polio/about/index.html",
    "malaria": "https://www.cdc.gov/malaria/about/index.html",
    "cholera": "https://www.cdc.gov/cholera/about/index.html",
    "diabetes": "https://medlineplus.gov/diabetes.html",
    "vitamind": "https://medlineplus.gov/vitamind.html",
    "greenhouse": "https://www.epa.gov/ghgemissions/overview-greenhouse-gases",
    "acidrain": "https://www.epa.gov/acidrain/what-acid-rain",
    "ozone": "https://www.epa.gov/ozone-pollution-and-your-patients-health/what-ozone",
    "rockyclimate": "https://www.nps.gov/romo/learn/nature/climatechange.htm",
    "yellowstone": "https://www.nps.gov/yell/learn/nature/geology.htm",
    "grandcanyon": "https://www.nps.gov/grca/learn/nature/geologicformations.htm",
    "monarch": "https://www.fws.gov/species/monarch-butterfly-danaus-plexippus",
    "condor": "https://www.fws.gov/species/california-condor-gymnogyps-californianus",
    "graywolf": "https://www.fws.gov/species/gray-wolf-canis-lupus",
    "fission": "https://www.energy.gov/science/doe-explainsnuclear-fission",
    "solar": "https://www.energy.gov/eere/solar/how-does-solar-work",
    "hurricane": "https://oceanservice.noaa.gov/facts/hurricane.html",
    "tornado": "https://www.weather.gov/safety/tornado",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--go", action="store_true", help="actually fetch (without it, only list the pages)")
    a = ap.parse_args()
    if not a.go:
        print("\n".join(f"{k:14} {v}" for k, v in PAGES.items()))
        return 0
    (OUT / "html").mkdir(parents=True, exist_ok=True)
    f = SafeFetcher(get_settings())
    manifest, failed = [], []
    for pid, url in PAGES.items():
        r = f.fetch(url)
        if not isinstance(r, FetchResult):
            failed.append((pid, r.reason)); continue
        d = extract_document(r, None)
        if not isinstance(d, ExtractedDoc):
            failed.append((pid, d.reason)); continue
        (OUT / f"{pid}.md").write_text(d.text, encoding="utf-8")
        (OUT / "html" / f"{pid}.html.gz").write_bytes(gzip.compress(r.content, mtime=0))
        manifest.append({"id": pid, "url": url, "final_url": r.final_url, "title": d.title, "licence": LICENCE,
                         "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "charset": r.charset,
                         "html_sha256": hashlib.sha256(r.content).hexdigest(), "text_sha256": d.text_sha256,
                         "extraction_quality": d.quality, "chars": len(d.text)})
        print(f"ok   {pid:14} {len(d.text):6} chars  q={d.quality}")
    (OUT / "pages.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    for pid, why in failed:
        print(f"FAIL {pid}: {why}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
