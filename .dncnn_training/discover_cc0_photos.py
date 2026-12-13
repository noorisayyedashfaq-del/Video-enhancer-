import concurrent.futures
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

UA = "ClearKitCleanRoomResearch/1.0 (dataset-audit)"
BASE_DIR = Path(__file__).resolve().parent

QUERIES = [
    "landscape", "mountain", "forest", "river", "ocean", "beach", "sunset", "sunrise",
    "city", "street", "building", "architecture", "bridge", "house", "village", "harbor",
    "portrait", "people", "child", "woman", "man", "face", "market", "cafe",
    "cat", "dog", "bird", "wildlife", "horse", "deer", "fish", "butterfly",
    "flower", "garden", "tree", "leaf", "park", "farm", "field", "meadow",
    "food", "fruit", "coffee", "kitchen", "bread", "restaurant",
    "car", "train", "boat", "bicycle", "road", "station", "night", "rain",
    "snow", "winter", "autumn", "spring", "cloud", "sky", "lake", "waterfall",
    "rock", "stone", "wood", "texture", "window", "door", "church", "temple",
    "library", "museum", "interior", "room", "camera", "concert", "sport", "hiking",
    "alley", "glacier", "lighthouse", "pier", "sailboat", "cliff", "volcano", "pond",
    "swan", "duck", "eagle", "owl", "fox", "squirrel", "bee", "rose", "tulip",
    "sunflower", "bamboo", "pine", "oak", "moss", "pebble", "sand", "wave", "fog",
    "mist", "shadow", "brick", "tile", "roof", "balcony", "stairs", "fountain",
    "barn", "tractor", "vineyard", "bakery", "tea", "pasta", "salad", "berry",
    "apple", "orange", "lemon", "cactus", "fern", "palace", "courtyard", "arch",
    "canal", "gondola", "tram", "subway", "festival", "lantern", "candle",
    "pottery", "woodwork", "craft", "guitar", "piano", "violin", "motorcycle",
    "sheep", "cow", "goat", "butterfly", "dragonfly", "mushroom", "moss", "stream",
    "canyon", "desert", "dune", "fjord", "bay", "island", "coast", "cliffside",
    "alleyway", "plaza", "square", "monument", "statue", "clock", "bell", "market",
    "vegetables", "cheese", "wine", "dessert", "cake", "soup", "noodles", "tea",
    "bridgewater", "meadows", "woodland", "orchard", "prairie", "tundra", "wetland", "marsh",
    "waterfall", "rapids", "creek", "brook", "estuary", "lagoon", "reef", "tide",
    "sunrise", "twilight", "dusk", "moonlight", "starlight", "storm", "lightning", "rainbow",
    "raindrop", "icicle", "frost", "snowfall", "hail", "drizzle", "breeze", "shadowplay",
    "cobblestone", "pavement", "sidewalk", "crosswalk", "staircase", "corridor", "hallway", "tunnel",
    "skyscraper", "cathedral", "mosque", "shrine", "pagoda", "castle", "fortress", "tower",
    "windmill", "watermill", "greenhouse", "conservatory", "gazebo", "pavilion", "amphitheater", "stadium",
    "bicycle", "scooter", "sailboat", "kayak", "canoe", "ferry", "locomotive", "trolley",
    "sparrow", "pigeon", "seagull", "heron", "kingfisher", "woodpecker", "hawk", "falcon",
    "rabbit", "hedgehog", "badger", "otter", "seal", "turtle", "frog", "lizard",
    "orchid", "lily", "daisy", "lavender", "poppy", "hibiscus", "lotus", "cherry_blossom",
    "fern", "lichen", "pinecone", "acorn", "bark", "driftwood", "boulder", "gravel",
    "ceramics", "textile", "fabric", "linen", "wool", "leather", "brass", "copper"
]

BAD_RE = re.compile(
    r"(scan|scanned|book|page|manuscript|folio|codex|map|atlas|chart|diagram|graph|"
    r"herbarium|specimen|coat_of_arms|crest|seal|flag|logo|signature|letter|patent|"
    r"newspaper|engraving|etching|woodcut|lithograph|postcard|stamp|coin|banknote|"
    r"screenshot|sheet_music|microfilm|plate_\d|pdf|illustration|drawing|sketch|"
    r"cartoon|avatar|icon|table_|index_|frontispiece|title_page|archive|"
    r"MET\s|_MET_|painting|painted|canvas|oil_on|watercolor|watercolour|fresco|"
    r"tapestry|statue|sculpture|bust_of|portrait_of_|museum|artifact|artefact|"
    r"ceramic|porcelain|medal|DP\d{5}|DT\d{3,}|ep\d{2}|ap\d{2}|1[4-8]\d\d|19[0-4]\d)",
    re.IGNORECASE,
)


def fetch_kw(kw):
    found = []
    for gsroffset in (0, 50, 100):
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": (
                f'incategory:"CC-Zero" filetype:bitmap {kw} '
                '-scan -book -map -diagram -manuscript -painting -MET -watercolor -engraving -drawing'
            ),
            "gsrnamespace": 6,
            "gsrlimit": 50,
            "gsroffset": gsroffset,
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 640,
            "format": "json",
        }
        try:
            url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            break
        pages = data.get("query", {}).get("pages", {})
        if not pages:
            break
        for p in pages.values():
            title = p.get("title", "")
            if not title or BAD_RE.search(title):
                continue
            infos = p.get("imageinfo", [])
            if not infos:
                continue
            info = infos[0]
            mime = info.get("mime", "")
            if mime not in ("image/jpeg", "image/png"):
                continue
            w, h = info.get("width", 0), info.get("height", 0)
            if w < 480 or h < 360 or max(w, h) / max(1, min(w, h)) > 2.6:
                continue
            meta = info.get("extmetadata", {})
            lic_short = (meta.get("LicenseShortName", {}).get("value") or "").strip()
            lic_url = (meta.get("LicenseUrl", {}).get("value") or "").strip().lower()
            if lic_short != "CC0" and "publicdomain/zero/1.0" not in lic_url:
                continue
            obj_desc = meta.get("ImageDescription", {}).get("value") or ""
            cats = meta.get("Categories", {}).get("value") or ""
            artist = re.sub(r"<[^>]+>", "", (meta.get("Artist", {}).get("value") or "Unknown")).strip()
            if BAD_RE.search(obj_desc) or BAD_RE.search(cats) or BAD_RE.search(artist):
                continue
            thumb_url = info.get("thumburl") or info.get("url")
            if not thumb_url:
                continue
            found.append({
                "title": title,
                "url": thumb_url,
                "orig_url": info.get("url", ""),
                "orig_width": w,
                "orig_height": h,
                "mime": mime,
                "license": "CC0 1.0 Universal (Public Domain Dedication)",
                "license_short": lic_short or "CC0",
                "license_url": lic_url or "https://creativecommons.org/publicdomain/zero/1.0/",
                "artist": artist[:120],
                "query": kw,
                "media_type": "photograph",
                "commercial_use_allowed": True,
                "attribution_required": False,
            })
        if "continue" not in data or "gsroffset" not in data["continue"]:
            break
    return found


def main():
    cand_path = BASE_DIR / "candidates.json"
    candidates = json.loads(cand_path.read_text()) if cand_path.exists() else []
    seen = {c["title"] for c in candidates}
    if len(candidates) >= 2200:
        print(f"Already have {len(candidates)} verified CC0 candidates.", flush=True)
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(fetch_kw, list(dict.fromkeys(QUERIES))):
            for item in res:
                if item["title"] not in seen:
                    seen.add(item["title"])
                    candidates.append(item)
    tmp_path = BASE_DIR / "candidates.json.tmp"
    tmp_path.write_text(json.dumps(candidates, indent=2))
    tmp_path.replace(cand_path)
    print(f"DONE: {len(candidates)} unique verified CC0 photo candidates saved.", flush=True)


if __name__ == "__main__":
    main()
