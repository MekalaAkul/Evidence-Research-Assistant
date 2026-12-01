"""Hand-written fixtures for the extraction and chunking tests. All text is original (an invented river delta), so there is
nothing to license, and varied enough that the repetition check does not mistake it for a loop."""
import hashlib
import io
import random

from research_assistant.web.fetch import FetchResult
from research_assistant.web.search import SearchHit

PARAS = [
    "The Orsolya Delta is a low, fan-shaped plain where the river Orsolya divides into seven channels before reaching the Narrow Sea. "
    "For most of recorded history it supported dense rice farming, and by the nineteenth century roughly four hundred thousand people "
    "lived within a day's walk of the main channel. Surveyors who mapped the delta in 1871 counted more than two thousand irrigation "
    "gates, many of them still in use today.",
    "Rainfall in the delta is highly seasonal. Almost eighty percent of the yearly total arrives between June and September, when "
    "monsoon winds push moist air inland from the south. Farmers have long planted their main crop at the start of this season and "
    "harvested it before the first autumn storms, a schedule that leaves very little room for delay.",
    "A series of dry years in the 1930s tested this system severely. Records kept by the district granary show that the autumn harvest "
    "fell by nearly a third in 1934 and again in 1936. Officials responded by rationing seed grain and by digging two emergency "
    "canals, but historians disagree about how much these measures actually helped.",
    "The post-war period brought new pumps and new fertilisers. Yields roughly doubled between 1950 and 1975, and the delta became a "
    "net exporter of rice for the first time. Engineers also raised the riverbanks with earth embankments, which protected villages "
    "from flooding but trapped silt inside the channels and slowly raised the riverbed above the surrounding fields.",
    "By the 1990s this raised riverbed had become a chronic problem. Each flood season the channels overflowed in new places, and the "
    "cost of repairing embankments grew every year. A national commission estimated that maintenance already consumed nearly half of "
    "the regional agricultural budget, a figure that critics said was far too high for a single province.",
    "Salt is the other persistent threat. When river flow is low, seawater moves upstream through the outer channels and contaminates "
    "wells and fields. Researchers who monitored conductivity at forty stations found that the salt front advanced by about eleven "
    "kilometres during the driest month of 2016, reaching villages that had never reported salt damage before.",
    "Local responses have been varied. Some communities have switched to salt-tolerant rice varieties that were developed at the "
    "provincial research station. Others have dug small storage ponds that capture monsoon rain for use in the dry months, and a few "
    "have abandoned rice entirely in favour of shrimp farming, which tolerates brackish water but creates its own pollution problems.",
    "Planners now talk about managed retreat in the outermost districts. The idea is to stop defending the lowest land and to "
    "concentrate protection on the inner delta, where soils are richer and the population is denser. The proposal is politically "
    "difficult, because it asks families to leave land that their ancestors cultivated for generations.",
    "Climate projections add urgency to the debate. Most models suggest that sea level in the region will rise by between thirty and "
    "eighty centimetres before the end of the century, and that monsoon rainfall will become more intense but less predictable. Taken "
    "together, these changes would increase both flooding and salinity at the same time.",
    "Whatever policy is chosen, researchers agree that better data would help. At present the delta has only one continuous tide gauge "
    "and fewer than twenty rainfall stations, which makes it hard to calibrate flood models. A modest investment in monitoring, they "
    "argue, would pay for itself within a decade by reducing the cost of poorly targeted construction.",
]

REFERENCES = [
    "Hallam, P. (2019). Silt and embankments in the Orsolya channels. Journal of Delta Studies, 12(3), 45-67.",
    "Okoro, N., & Varga, I. (2020). Salt intrusion after the dry year. Coastal Review, 8, 1-20. doi:10.1000/orsolya.2020.7",
    "Lindqvist, A. (2021). Counting irrigation gates. Annals of Water History, 3, 9-30.",
]

DELTA_TABLE = ("<table><tr><th>Decade</th><th>Yield (t/ha)</th></tr><tr><td>1950s</td><td>2.1</td></tr>"
               "<tr><td>1960s</td><td>2.9</td></tr><tr><td>1970s</td><td>4.2</td></tr></table>")


def article_html(*, title="The Orsolya Delta - Example Geographic Review", extra_sections="", references=True, head_extra="",
                 nav=True, footer=True) -> str:
    p = [f"<p>{t}</p>" for t in PARAS]
    refs = ("<h2>References</h2><ol>" + "".join(f"<li>{r}</li>" for r in REFERENCES) + "</ol>") if references else ""
    return (f'<html><head><title>{title}</title><meta name="author" content="A. Researcher">'
            f'<meta property="article:published_time" content="2023-02-08">{head_extra}</head><body>'
            + ('<nav><a href="/">Home</a> <a href="/about">About</a> <a href="/contact">Contact</a></nav>' if nav else "")
            + f"<article><h1>The Orsolya Delta</h1>{p[0]}{p[1]}<h2>Climate and harvests</h2>{p[2]}{p[3]}"
              f"<ul><li>Dry years cut the harvest</li><li>New pumps raised yields</li></ul>"
              f"<h2>Engineering</h2>{p[4]}{DELTA_TABLE}<h2>Salt and responses</h2>{p[5]}{p[6]}"
              f"<h2>The future</h2>{p[7]}{p[8]}{p[9]}{extra_sections}{refs}</article>"
            + ("<footer>Copyright 2023 Example Geographic Review. Subscribe to our newsletter.</footer>" if footer else "")
            + "</body></html>")


def markdown_article(*, references=True) -> str:
    """The same article as plain markdown, as a search provider would hand it over."""
    out = ["# The Orsolya Delta", PARAS[0], PARAS[1], "## Climate and harvests", PARAS[2], PARAS[3], "## Engineering", PARAS[4],
           "## Salt and responses", PARAS[5], PARAS[6], "## The future", PARAS[7], PARAS[8], PARAS[9]]
    if references:
        out += ["## References"] + [f"{i}. {r}" for i, r in enumerate(REFERENCES, 1)]
    return "\n\n".join(out)


def fetched(content, *, charset="utf-8", kind="html", url="https://example.org/delta", ctype=None) -> FetchResult:
    data = content.encode(charset or "utf-8") if isinstance(content, str) else content
    return FetchResult(url, url, kind, data, ctype or {"html": "text/html", "pdf": "application/pdf", "text": "text/plain"}[kind],
                       charset, 200, (), 0.1)


def hit(url="https://example.org/delta", *, raw_content=None, title="The Orsolya Delta", published=None, snippet="") -> SearchHit:
    return SearchHit(url=url, canonical_url=url, domain="example.org", title=title, snippet=snippet, score=0.8,
                     raw_content=raw_content, published=published, provider_id="r1")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def varied_lines(n: int, seed: int = 7) -> list[str]:
    """n short, different, punctuated lines (under 40 characters each) that do not repeat any 3-word run."""
    rng = random.Random(seed)
    words = ["amber", "ridge", "lantern", "harbour", "copper", "meadow", "signal", "orchard", "granite", "willow", "ferry", "quarry",
             "market", "beacon", "cistern", "lagoon", "timber", "bramble", "saddle", "furnace", "tavern", "anchor", "pasture", "kiln"]
    seen, out = set(), []
    while len(out) < n:
        a, b, c = rng.sample(words, 3)
        if (a, b) in seen or (b, c) in seen:
            continue
        seen.update({(a, b), (b, c)})
        out.append(f"{a.capitalize()} {b} near the {c}.")
    return out


# ---- PDFs without any copyrighted material --------------------------------------------------------------------------------------
def make_pdf(pages: list[list[str]], *, encrypt: str | None = None) -> bytes:
    """A real, minimal PDF: one Helvetica text object per page, one line per list item. `encrypt` sets an RC4 user password
    (RC4 needs no extra library; AES would need `cryptography`)."""
    objs: list[bytes] = []

    def add(b: bytes) -> int:
        objs.append(b)
        return len(objs)
    add(b"<< /Type /Catalog /Pages 2 0 R >>")
    add(b"<< /Type /Pages /Kids [KIDS] /Count %d >>" % len(pages))
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")   # else 0x27 reads back as a curly quote
    kids = []
    for lines in pages:
        esc = lambda t: t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")  # noqa: E731
        stream = ("BT /F1 11 Tf 72 740 Td 14 TL " + " ".join(f"({esc(l)}) Tj T*" for l in lines) + " ET") if lines else ""
        cs = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream.encode("latin-1") + b"\nendstream")
        kids.append(add(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R /Resources << /Font << /F1 %d 0 R >> >> >>"
                        % (cs, font)))
    objs[1] = objs[1].replace(b"KIDS", b" ".join(b"%d 0 R" % k for k in kids))
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    data = bytes(out)
    if encrypt:
        from pypdf import PdfReader, PdfWriter
        w = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
        w.encrypt(encrypt, algorithm="RC4-128")
        buf = io.BytesIO()
        w.write(buf)
        data = buf.getvalue()
    return data
