import os
import re
import json
import math
import time
import smtplib
import statistics
import unicodedata
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

import requests
from bs4 import BeautifulSoup
import pandas as pd
import firebase_admin
from firebase_admin import credentials, firestore

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# --- KONFIGURACE HLEDÁNÍ ---
MIN_PRICE = 350_000
MAX_PRICE = 4_000_000
IDEAL_PRICE = 3_000_000
PRAHA_LAT, PRAHA_LON = 50.0755, 14.4378
MAX_DRIVE_MINUTES = 95

# Kraje Sreality: 11=Středočeský, 5=Ústecký, 6=Liberecký, 3=Plzeňský, 2=Jihočeský, 9=Vysočina, 7=Královéhradecký
SREALITY_REGIONS = [11, 5, 6, 3, 2, 9, 7]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept-Language": "cs-CZ,cs;q=0.9",
}

# Povolujeme POUZE domy, chaty, chalupy a usedlosti
ALLOWED_TYPE_RE = re.compile(
    r"\b(dům|dum|domu|domy|rd|rodinn[ýé]|chat[ayěu]|chalup[ayěu]|usedlost|hájenk|srub|roubenk|bungalov|rekreačn[íího]+\s+objekt)",
    re.IGNORECASE,
)

# Tvrdý zákaz pro garáže, byty, samotné pozemky, komerční objekty a mobilheimy jako hlavní předmět prodeje
FORBIDDEN_MAIN_SUBJECT_RE = re.compile(
    r"("
    r"^\s*(prodej|prodám|nabízím[e]?|koupě)?\s*(,\s*)?(bytu|byt\b|garáž[eí]?|garaz[ei]?|garážov[éého]+\s+stání|parkovac[íího]+\s+stání|pozemku|pozemek|stavebn[íího]+\s+pozemku|orn[éá]\s+půd|lesa|komerčn|kancelář|sklad[u]?|činžovn|bytov[ýého]+\s+d)"
    r"|\b(pronájem|pronajmu|podnájem|hledám\s+ke\s+koupi|koupím)\b"
    r"|\b(mobilheim|mobilní\s+dům|maringotk|hausbót|obytn[ýá]\s+kontejner)\b"
    r")",
    re.IGNORECASE,
)

POSITIVE_PATTERNS = {
    "jednopodlažní / přízemní": r"\b(přízemní|jednopodlažní|1\s*\.?\s*np|bungalov|bez\s*schodů|vstup\s*na\s*zahradu)\b",
    "slunné místo / kopce": r"\b(slunn[ýáé]|jižní\s*svah|výhled|v\s*kopc|na\s*kopci|les[ay]?|přírod[ěa])\b",
    "voda a odpad (kanalizace/septik)": r"\b(vodovod|obecní\s*vod|kanalizac|septik|jímk|čov)\b",
    "elektřina": r"\b(elektřin|230\s*v|400\s*v|220\s*v)\b",
    "ihned obyvatelné": r"\b(k\s*nastěhování|dobr[ýé]m?\s*stav|udržovan|po\s*částečné\s*rekonstrukci|obyvateln)\b",
}

NEGATIVE_PATTERNS = {
    "nutná kompletní rekonstrukce / demolice": r"\b(k\s*demolici|kompletní\s*rekonstrukc|celkov[áé]\s*rekonstrukc|havarijní|zřícenin)\b",
    "bez elektřiny / vody": r"\b(bez\s*elektřiny|není\s*zavedena\s*elektřina|bez\s*vody)\b",
    "aukce / podíl": r"\b(aukc[ei]|dražb[aě]|spoluvlastnick[ýé]\s*podíl|exekuc)\b",
}


def init_firestore():
    sa_json = os.environ["FIREBASE_SERVICE_ACCOUNT"]
    cred = credentials.Certificate(json.loads(sa_json))
    if not firebase_admin._apps:
        firebase_admin.initialize_app(cred)
    return firestore.client()


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s or "") if unicodedata.category(c) != "Mn").lower()


def normalize_municipality(locality: str) -> str:
    """Vytáhne čistý název obce pro párování duplicit napříč portály."""
    if not locality:
        return ""
    text = re.sub(r"\b\d{3}\s?\d{2}\b", "", locality)  # Pryč s PSČ
    # Odstraníme názvy ulic s čísly nebo označení okresů
    parts = [p.strip() for p in re.split(r"[,–—\-/]", text) if p.strip()]
    filtered = [
        p for p in parts
        if not re.search(r"\b(okres|kraj|ulice|č\.?\s*p|č\.?\s*ev)\b", p, re.IGNORECASE)
    ]
    base = filtered[0] if filtered else (parts[0] if parts else "")
    # U obcí typu "Petrov u Prahy" vs "Petrov" vezmeme kořen, ale necháme víceslovné názvy jako "Mníšek pod Brdy"
    base = re.sub(r"\s+u\s+[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]\w+$", "", base).strip()
    norm = re.sub(r"[^a-z0-9 ]", "", strip_accents(base)).strip()
    return norm


def is_valid_house_or_cottage(title: str, url: str = "") -> bool:
    """Vrátí True pouze pro dům, chatu nebo chalupu. Vyřadí byty, garáže, pozemky a mobilheimy."""
    t = (title or "").strip()
    u = (url or "").lower()
    if not t:
        return False
    if FORBIDDEN_MAIN_SUBJECT_RE.search(t):
        return False
    if any(bad in u for bad in ["/prodej/byt", "/prodej/garaz", "/prodej/pozem", "/pronajem/", "/nabidka-pronajem/"]):
        return False
    # Pokud titulek mluví o zahradě, musí v něm být výslovně i chata/chalupa/dům
    if re.search(r"^\s*(prodej|prodám)?\s*zahrad[ay]", t, re.IGNORECASE) and not ALLOWED_TYPE_RE.search(t):
        return False
    return bool(ALLOWED_TYPE_RE.search(t))


def estimate_drive_from_prague(lat: float, lon: float) -> tuple[int, int]:
    if not lat or not lon:
        return 0, 70
    r = 6371.0
    dlat = math.radians(lat - PRAHA_LAT)
    dlon = math.radians(lon - PRAHA_LON)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(PRAHA_LAT)) * math.cos(math.radians(lat)) * math.sin(dlon / 2) ** 2
    air_km = r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    road_km = int(round(air_km * 1.28))
    edge_km = max(5, road_km - 12)
    minutes = int(round((edge_km / 68.0) * 60 + 10))
    return road_km, minutes


def parse_areas(text: str) -> tuple[float, float]:
    nums = [
        float(x.replace("\xa0", "").replace(" ", ""))
        for x in re.findall(r"(\d[\d\s\xa0]*)\s*m[²2]", (text or "").lower())
    ]
    nums = [n for n in nums if 10 <= n <= 50_000]
    if len(nums) >= 2:
        # Menší číslo bývá užitná plocha stavby, větší pozemek
        return min(nums[0], nums[1]), max(nums[0], nums[1])
    if len(nums) == 1:
        return nums[0], 0.0
    return 0.0, 0.0


def extract_district(locality: str) -> str:
    parts = [p.strip() for p in (locality or "").split(",")]
    for p in reversed(parts):
        if "okres" in p.lower() or "kraj" in p.lower():
            return p
    return parts[-1] if parts else "Okolí Prahy"


def is_duplicate(a: dict, b: dict) -> bool:
    """Porovná dva inzeráty z různých portálů a rozhodne, zda jde o tutéž nemovitost."""
    pa, pb = a.get("price", 0), b.get("price", 0)
    if not pa or not pb:
        return False
    # Cena se u stejné nemovitosti na více webech liší málokdy o víc než 5 %
    if abs(pa - pb) > max(pa, pb) * 0.05:
        return False

    # 1. Přesná shoda podle blízkých GPS souřadnic (~250 m)
    if a.get("lat") and b.get("lat") and a.get("lon") and b.get("lon"):
        if abs(a["lat"] - b["lat"]) < 0.0025 and abs(a["lon"] - b["lon"]) < 0.0035:
            return True

    # 2. Shoda podle názvu obce + podobné výměry domu nebo pozemku
    ma = a.get("muni_norm") or normalize_municipality(a.get("locality", ""))
    mb = b.get("muni_norm") or normalize_municipality(b.get("locality", ""))
    if not ma or not mb or (ma != mb and ma not in mb and mb not in ma):
        return False

    ua, ub = a.get("usable_m2", 0), b.get("usable_m2", 0)
    la, lb = a.get("land_m2", 0), b.get("land_m2", 0)

    usable_close = (ua > 20 and ub > 20 and abs(ua - ub) <= max(12.0, max(ua, ub) * 0.15))
    land_close = (la > 80 and lb > 80 and abs(la - lb) <= max(40.0, max(la, lb) * 0.12))
    exact_price = abs(pa - pb) <= 15_000

    return usable_close or land_close or (exact_price and (ua == 0 or ub == 0))


def analyze_text_signals(text: str) -> tuple[list[str], list[str], float]:
    low = (text or "").lower()
    pros, cons = [], []
    bonus = 0.0
    for label, pattern in POSITIVE_PATTERNS.items():
        if re.search(pattern, low):
            pros.append(label)
            bonus += 7.0
    for label, pattern in NEGATIVE_PATTERNS.items():
        if re.search(pattern, low):
            cons.append(label)
            bonus -= 18.0
    return pros, cons, bonus


# ==========================================
# KONEKTOR 1: SREALITY.CZ
# ==========================================
def fetch_sreality_detail_text(hash_id: str) -> str:
    try:
        resp = requests.get(f"https://www.sreality.cz/api/cs/v2/estates/{hash_id}", headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return ""
        data = resp.json()
        desc = data.get("text", {}).get("value", "")
        items_txt = " | ".join(
            f"{i.get('name')}: {i.get('value')}"
            for i in data.get("items", [])
            if isinstance(i.get("value"), (str, int, float))
        )
        return f"{desc}\n{items_txt}"
    except Exception:
        return ""


def fetch_sreality() -> list[dict]:
    results = []
    for reg_id in SREALITY_REGIONS:
        url = "https://www.sreality.cz/api/cs/v2/estates"
        params = {
            "category_main_cb": 2,          # 2 = Domy (žádné byty=1, pozemky=3, komerční=4, ostatní/garáže=5)
            "category_sub_cb": "37|33|43",  # 37=Rodinný dům, 33=Chata, 43=Chalupa
            "category_type_cb": 1,          # 1 = Prodej
            "building_condition": "1|2|3|4|9",
            "czk_price_summary_order2": f"{MIN_PRICE}|{MAX_PRICE}",
            "locality_region_id": reg_id,
            "per_page": 60,
            "tms": int(time.time() * 1000),
        }
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=15)
            r.raise_for_status()
            estates = r.json().get("_embedded", {}).get("estates", [])
        except Exception as e:
            print(f"[Sreality] Chyba regionu {reg_id}: {e}")
            continue

        for est in estates:
            hash_id = str(est.get("hash_id"))
            price = est.get("price", 0)
            title = est.get("name", "")
            if not (MIN_PRICE <= price <= MAX_PRICE) or not is_valid_house_or_cottage(title):
                continue

            gps = est.get("gps", {})
            lat, lon = gps.get("lat", 0.0), gps.get("lon", 0.0)
            road_km, drive_min = estimate_drive_from_prague(lat, lon)
            if drive_min > MAX_DRIVE_MINUTES:
                continue

            locality = est.get("locality", "")
            usable_m2, land_m2 = parse_areas(title)
            if usable_m2 < 18:
                continue

            seo_loc = est.get("seo", {}).get("locality", "detail")
            detail_url = f"https://www.sreality.cz/detail/prodej/dum/chalupa/{seo_loc}/{hash_id}"
            images = est.get("_links", {}).get("images", [])
            img_url = images[0].get("href") if images else ""

            results.append({
                "id": f"sr_{hash_id}",
                "raw_hash": hash_id,
                "muni_norm": normalize_municipality(locality),
                "sources": ["Sreality"],
                "urls": {"Sreality": detail_url},
                "title": title,
                "locality": locality,
                "district": extract_district(locality),
                "usable_m2": usable_m2,
                "land_m2": land_m2,
                "price": price,
                "price_per_m2": round(price / usable_m2, 0),
                "lat": lat,
                "lon": lon,
                "road_km_prague": road_km,
                "drive_min_prague": drive_min,
                "image_url": img_url,
            })
        time.sleep(0.5)
    print(f"[Sreality] Načteno {len(results)} nabídek.")
    return results


# ==========================================
# KONEKTOR 2: iDNES REALITY
# ==========================================
def fetch_idnes_reality() -> list[dict]:
    results = []
    kraje = ["stredocesky-kraj", "liberecky-kraj", "ustecky-kraj", "jihocesky-kraj", "plzensky-kraj", "kraj-vysocina"]
    urls = []
    for kr in kraje:
        urls.append(f"https://reality.idnes.cz/s/prodej/chaty-chalupy/cena-do-{MAX_PRICE}/{kr}/")
        urls.append(f"https://reality.idnes.cz/s/prodej/domy/cena-do-{MAX_PRICE}/{kr}/")

    for page_url in urls:
        try:
            r = requests.get(page_url, headers=HEADERS, timeout=15)
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for card in soup.select("div.c-products__item"):
                link_el = card.select_one("a.c-products__link")
                title_el = card.select_one("h2.c-products__title")
                loc_el = card.select_one("p.c-products__info")
                price_el = card.select_one("p.c-products__price")
                img_el = card.select_one("img")
                if not (link_el and title_el and price_el):
                    continue

                href = link_el.get("href", "")
                title = " ".join(title_el.get_text().split())
                if not is_valid_house_or_cottage(title, href):
                    continue

                price_digits = re.sub(r"[^\d]", "", price_el.get_text())
                if not price_digits:
                    continue
                price = int(price_digits)
                if not (MIN_PRICE <= price <= MAX_PRICE):
                    continue

                item_id = href.rstrip("/").split("/")[-1]
                locality = " ".join(loc_el.get_text().split()) if loc_el else ""
                usable_m2, land_m2 = parse_areas(title)
                if usable_m2 < 18:
                    usable_m2 = 65.0

                img_url = (img_el.get("data-src") or img_el.get("src") or "") if img_el else ""

                results.append({
                    "id": f"idnes_{item_id}",
                    "raw_hash": "",
                    "muni_norm": normalize_municipality(locality),
                    "sources": ["iDNES"],
                    "urls": {"iDNES": href},
                    "title": title,
                    "locality": locality,
                    "district": extract_district(locality),
                    "usable_m2": usable_m2,
                    "land_m2": land_m2,
                    "price": price,
                    "price_per_m2": round(price / usable_m2, 0),
                    "lat": 0.0,
                    "lon": 0.0,
                    "road_km_prague": 0,
                    "drive_min_prague": 70,
                    "image_url": img_url,
                })
            time.sleep(0.6)
        except Exception as e:
            print(f"[iDNES] Chyba {page_url}: {e}")
    print(f"[iDNES] Načteno {len(results)} nabídek.")
    return results


# ==========================================
# KONEKTOR 3: BEZREALITKY.CZ
# ==========================================
def fetch_bezrealitky() -> list[dict]:
    results = []
    urls = [
        "https://www.bezrealitky.cz/vypis/nabidka-prodej/chata-chalupa/stredocesky-kraj",
        "https://www.bezrealitky.cz/vypis/nabidka-prodej/dum/stredocesky-kraj",
        "https://www.bezrealitky.cz/vypis/nabidka-prodej/chata-chalupa/liberecky-kraj",
        "https://www.bezrealitky.cz/vypis/nabidka-prodej/chata-chalupa/ustecky-kraj",
        "https://www.bezrealitky.cz/vypis/nabidka-prodej/chata-chalupa/jihocesky-kraj",
        "https://www.bezrealitky.cz/vypis/nabidka-prodej/chata-chalupa/plzensky-kraj",
    ]
    for page_url in urls:
        try:
            r = requests.get(page_url, headers=HEADERS, timeout=15)
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for a_tag in soup.select("a[href*='/nemovitosti-byty-domy/']"):
                href = a_tag.get("href", "")
                if not href.startswith("http"):
                    href = "https://www.bezrealitky.cz" + href
                card = a_tag.find_parent("article") or a_tag.parent
                card_text = " ".join(card.get_text(" ").split()) if card else ""

                price_match = re.search(r"(\d[\d\s\xa0]{4,})\s*Kč", card_text)
                if not price_match:
                    continue
                price = int(re.sub(r"[^\d]", "", price_match.group(1)))
                if not (MIN_PRICE <= price <= MAX_PRICE):
                    continue

                title = " ".join(a_tag.get_text(" ").split())
                if not is_valid_house_or_cottage(title, href):
                    continue

                item_id = href.rstrip("/").split("/")[-1].split("-")[0]
                if any(x["id"] == f"br_{item_id}" for x in results):
                    continue

                usable_m2, land_m2 = parse_areas(card_text)
                if usable_m2 < 18:
                    usable_m2 = 65.0

                # Lokalita bývá hned za názvem typu
                loc_clean = re.sub(r"^Prodej\s+(chaty,\s*chalupy|domu)\s*", "", title, flags=re.IGNORECASE).strip()
                img_el = card.select_one("img") if card else None
                img_url = (img_el.get("src") or img_el.get("data-src") or "") if img_el else ""

                results.append({
                    "id": f"br_{item_id}",
                    "raw_hash": "",
                    "muni_norm": normalize_municipality(loc_clean),
                    "sources": ["Bezrealitky"],
                    "urls": {"Bezrealitky": href},
                    "title": f"Prodej domu/chalupy {int(usable_m2)} m²",
                    "locality": loc_clean or "Středočeský kraj",
                    "district": extract_district(loc_clean),
                    "usable_m2": usable_m2,
                    "land_m2": land_m2,
                    "price": price,
                    "price_per_m2": round(price / usable_m2, 0),
                    "lat": 0.0,
                    "lon": 0.0,
                    "road_km_prague": 0,
                    "drive_min_prague": 65,
                    "image_url": img_url,
                    "extra_text": card_text,
                })
            time.sleep(0.7)
        except Exception as e:
            print(f"[Bezrealitky] Chyba {page_url}: {e}")
    print(f"[Bezrealitky] Načteno {len(results)} nabídek.")
    return results


# ==========================================
# KONEKTOR 4: ČESKÉREALITY.CZ
# ==========================================
def fetch_ceskereality() -> list[dict]:
    results = []
    # ČeskéReality mají krajské subdomény nebo celkový výpis chat/chalup a rodinných domů
    urls = [
        f"https://www.ceskereality.cz/prodej/chaty-chalupy/nejvyssi-cena-{MAX_PRICE}/",
        f"https://stredo.ceskereality.cz/prodej/chaty-chalupy/nejvyssi-cena-{MAX_PRICE}/",
        f"https://stredo.ceskereality.cz/prodej/rodinne-domy/nejvyssi-cena-{MAX_PRICE}/",
    ]
    for page_url in urls:
        try:
            r = requests.get(page_url, headers=HEADERS, timeout=15)
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for article in soup.select("article, div.i-estate"):
                link_el = article.select_one("h2 a, h3 a, a[href*='.html']")
                if not link_el:
                    continue
                href = link_el.get("href", "")
                if not href.startswith("http"):
                    href = "https://www.ceskereality.cz" + href

                title = " ".join(link_el.get_text(" ").split())
                if not is_valid_house_or_cottage(title, href):
                    continue

                full_text = " ".join(article.get_text(" ").split())
                price_match = re.search(r"(\d[\d\s\xa0]{4,})\s*Kč", full_text)
                if not price_match:
                    continue
                price = int(re.sub(r"[^\d]", "", price_match.group(1)))
                if not (MIN_PRICE <= price <= MAX_PRICE):
                    continue

                id_match = re.search(r"-(\d+)\.html", href)
                item_id = id_match.group(1) if id_match else str(abs(hash(href)))[:10]
                if any(x["id"] == f"cr_{item_id}" for x in results):
                    continue

                usable_m2, land_m2 = parse_areas(f"{title} {full_text}")
                if usable_m2 < 18:
                    usable_m2 = 65.0

                # V titulku ČeskýchRealit bývá "Prodej chaty 70 m² Mníšek pod Brdy, Rymaně"
                loc_guess = re.sub(r"^Prodej\s+\S+(\s+\S+)?\s+\d+\s*m[²2]\s*", "", title, flags=re.IGNORECASE).strip()
                img_el = article.select_one("img")
                img_url = (img_el.get("data-src") or img_el.get("src") or "") if img_el else ""

                results.append({
                    "id": f"cr_{item_id}",
                    "raw_hash": "",
                    "muni_norm": normalize_municipality(loc_guess),
                    "sources": ["ČeskéReality"],
                    "urls": {"ČeskéReality": href},
                    "title": title,
                    "locality": loc_guess or "ČR",
                    "district": extract_district(loc_guess),
                    "usable_m2": usable_m2,
                    "land_m2": land_m2,
                    "price": price,
                    "price_per_m2": round(price / usable_m2, 0),
                    "lat": 0.0,
                    "lon": 0.0,
                    "road_km_prague": 0,
                    "drive_min_prague": 70,
                    "image_url": img_url,
                    "extra_text": full_text[:1500],
                })
            time.sleep(0.7)
        except Exception as e:
            print(f"[ČeskéReality] Chyba {page_url}: {e}")
    print(f"[ČeskéReality] Načteno {len(results)} nabídek.")
    return results


# ==========================================
# KONEKTOR 5: BAZOŠ REALITY (chaty + domy do ~85 km od Prahy)
# ==========================================
def fetch_bazos() -> list[dict]:
    results = []
    # hlokalita=11000 (Praha) + okolní okruh 85 km, pouze rubriky chata a dum
    urls = [
        f"https://reality.bazos.cz/prodam/chata/?hlokalita=11000&humkreis=85&cenaod={MIN_PRICE}&cenado={MAX_PRICE}",
        f"https://reality.bazos.cz/prodam/dum/?hlokalita=11000&humkreis=85&cenaod={MIN_PRICE}&cenado={MAX_PRICE}",
    ]
    for page_url in urls:
        try:
            r = requests.get(page_url, headers=HEADERS, timeout=15)
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for box in soup.select("div.inzeraty.inzeratyflex"):
                title_a = box.select_one("h2.nadpis a")
                price_el = box.select_one("div.inzeratycena")
                loc_el = box.select_one("div.inzeratylok")
                desc_el = box.select_one("div.popis")
                img_el = box.select_one("img.obrazek")
                if not (title_a and price_el):
                    continue

                href = title_a.get("href", "")
                if not href.startswith("http"):
                    href = "https://reality.bazos.cz" + href

                title = " ".join(title_a.get_text(" ").split())
                if not is_valid_house_or_cottage(title, href):
                    continue

                price_digits = re.sub(r"[^\d]", "", price_el.get_text())
                if not price_digits:
                    continue
                price = int(price_digits)
                if not (MIN_PRICE <= price <= MAX_PRICE):
                    continue

                id_match = re.search(r"/inzerat/(\d+)/", href)
                item_id = id_match.group(1) if id_match else str(abs(hash(href)))[:10]
                if any(x["id"] == f"bz_{item_id}" for x in results):
                    continue

                locality = " ".join(loc_el.get_text(" ").split()) if loc_el else "Okolí Prahy"
                desc_txt = " ".join(desc_el.get_text(" ").split()) if desc_el else ""
                usable_m2, land_m2 = parse_areas(f"{title} {desc_txt}")
                if usable_m2 < 18:
                    usable_m2 = 60.0

                img_url = img_el.get("src", "") if img_el else ""

                results.append({
                    "id": f"bz_{item_id}",
                    "raw_hash": "",
                    "muni_norm": normalize_municipality(locality),
                    "sources": ["Bazoš"],
                    "urls": {"Bazoš": href},
                    "title": title,
                    "locality": locality,
                    "district": extract_district(locality),
                    "usable_m2": usable_m2,
                    "land_m2": land_m2,
                    "price": price,
                    "price_per_m2": round(price / usable_m2, 0),
                    "lat": 0.0,
                    "lon": 0.0,
                    "road_km_prague": 0,
                    "drive_min_prague": 65,
                    "image_url": img_url,
                    "extra_text": desc_txt,
                })
            time.sleep(0.8)
        except Exception as e:
            print(f"[Bazoš] Chyba {page_url}: {e}")
    print(f"[Bazoš] Načteno {len(results)} nabídek.")
    return results


def train_and_score(all_docs: list[dict]) -> dict[str, float]:
    df = pd.DataFrame(all_docs)
    df["description"] = df.get("description", pd.Series("", index=df.index)).fillna("")
    df["price_diff_pct"] = df.get("price_diff_pct", pd.Series(0.0, index=df.index)).fillna(0.0)
    df["rule_bonus"] = df.get("rule_bonus", pd.Series(0.0, index=df.index)).fillna(0.0)
    df["land_m2"] = df.get("land_m2", pd.Series(0.0, index=df.index)).fillna(0.0)

    price_bonus = ((IDEAL_PRICE - df["price"]) / 200_000).clip(-8, 10)
    drive_bonus = ((75 - df["drive_min_prague"]) * 0.25).clip(-8, 8)
    heuristic = (55 - df["price_diff_pct"] * 0.35 + df["rule_bonus"] + price_bonus + drive_bonus).clip(5, 98)

    labeled = df[df["status"].isin([1, -1])].copy()
    if (labeled["status"] == 1).sum() < 6 or (labeled["status"] == -1).sum() < 6:
        return dict(zip(df["id"], heuristic.round(1)))

    y = (labeled["status"] == 1).astype(int)
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=350, ngram_range=(1, 2)), "description"),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["district"]),
            ("num", StandardScaler(), ["usable_m2", "land_m2", "price", "price_diff_pct", "drive_min_prague"]),
        ]
    )
    model = Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=500)),
    ])
    model.fit(labeled, y)
    ml_probs = pd.Series(model.predict_proba(df)[:, 1] * 100, index=df.index)
    blended = (0.7 * ml_probs + 0.3 * heuristic).clip(1, 99).round(1)
    return dict(zip(df["id"], blended))


def send_email_digest(new_hits: list[dict], fav_districts: set[str]):
    smtp_user = os.environ.get("SMTP_EMAIL")
    smtp_pass = os.environ.get("SMTP_APP_PASSWORD")
    recipients_raw = os.environ.get("NOTIFY_EMAILS", "")
    app_url = os.environ.get("FIREBASE_APP_URL", "")

    if not (smtp_user and smtp_pass and recipients_raw and new_hits):
        return

    recipients = [e.strip() for e in recipients_raw.split(",") if e.strip()]
    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"🏡 {len(new_hits)} nových tipů na dům/chalupu do 1.5h od Prahy"
    msg["From"] = smtp_user
    msg["To"] = ", ".join(recipients)

    cards_html = ""
    for it in sorted(new_hits, key=lambda x: x.get("ai_score", 0), reverse=True)[:10]:
        price_fmt = f"{int(it['price']):,}".replace(",", " ")
        diff = it.get("price_diff_pct", 0)
        fav_tag = "⭐ Váš oblíbený region | " if it["district"] in fav_districts else ""
        pros_str = ", ".join(it.get("pros", [])) or "Základní shoda parametrů"
        links_html = " &bull; ".join(
            f'<a href="{u}" style="color:#2563eb;">{s}</a>' for s, u in it.get("urls", {}).items()
        )
        cards_html += f"""
        <div style="border:1px solid #e2e8f0;border-radius:10px;padding:14px;margin-bottom:14px;font-family:sans-serif;">
          <h3 style="margin:0 0 6px 0;">{it['title']} — {it['locality']}</h3>
          <p style="margin:4px 0;color:#1e293b;">
            <strong>{price_fmt} Kč</strong> ({diff} % vs. okres) &bull; Dojezd ~{it['drive_min_prague']} min &bull;
            Pozemek: {int(it['land_m2'])} m²
          </p>
          <p style="margin:4px 0;font-size:13px;color:#0f766e;">{fav_tag}Shoda: <strong>{it.get('ai_score', 50)} %</strong> ({pros_str})</p>
          <p style="margin:6px 0 0 0;font-size:13px;">Portály: {links_html}</p>
        </div>
        """

    html_body = f"""
    <html><body style="font-family:sans-serif;max-width:640px;margin:auto;">
      <h2>Nové domy a chalupy z 5 portálů (bez duplicit)</h2>
      {cards_html}
      <p><a href="{app_url}">Otevřít vaši nástěnku se srdíčky &rarr;</a></p>
    </body></html>
    """
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(smtp_user, smtp_pass)
        server.sendmail(smtp_user, recipients, msg.as_string())


def cleanup_existing_db(col, existing_docs: dict) -> dict:
    """Vyčistí databázi od případných starších garáží/bytů a sloučí nově odhalené duplicity."""
    cleaned = {}
    removed_invalid = 0
    merged_existing = 0

    for doc_id, doc_data in list(existing_docs.items()):
        first_url = next(iter(doc_data.get("urls", {}).values()), "")
        if not is_valid_house_or_cottage(doc_data.get("title", ""), first_url):
            col.document(doc_id).delete()
            removed_invalid += 1
            continue

        doc_data["muni_norm"] = doc_data.get("muni_norm") or normalize_municipality(doc_data.get("locality", ""))

        # Zkontrolujeme, zda už v cleaned není tentýž dům z jiného portálu
        dup = next((c for c in cleaned.values() if is_duplicate(c, doc_data)), None)
        if dup:
            merged_urls = {**dup.get("urls", {}), **doc_data.get("urls", {})}
            merged_sources = sorted(list(set(dup.get("sources", []) + doc_data.get("sources", []))))
            # Zachováme srdíčko/skrytí, pokud už uživatel jeden z duplicitních záznamů hodnotil
            keep_status = dup.get("status", 0) or doc_data.get("status", 0)
            col.document(dup["id"]).update({
                "urls": merged_urls,
                "sources": merged_sources,
                "status": keep_status,
            })
            col.document(doc_id).delete()
            dup["urls"] = merged_urls
            dup["sources"] = merged_sources
            dup["status"] = keep_status
            merged_existing += 1
        else:
            cleaned[doc_id] = doc_data

    if removed_invalid or merged_existing:
        print(f"[Úklid DB] Smazáno nevhodných (byty/garáže): {removed_invalid}, sloučeno starších duplicit: {merged_existing}.")
    return cleaned


def main():
    db = init_firestore()
    col = db.collection("listings")

    raw_existing = {doc.id: {"id": doc.id, **doc.to_dict()} for doc in col.stream()}
    existing_docs = cleanup_existing_db(col, raw_existing)

    # Pořadí od nejstrukturovanějších dat (Sreality mají přesné GPS a plný popis) po inzertní weby
    scraped = (
        fetch_sreality()
        + fetch_bezrealitky()
        + fetch_idnes_reality()
        + fetch_ceskereality()
        + fetch_bazos()
    )
    print(f"Staženo celkem {len(scraped)} kandidátů ze všech 5 portálů.")

    new_ids = []
    merged_count = 0

    for it in scraped:
        if it["id"] in existing_docs:
            continue

        dup_doc = next((d for d in existing_docs.values() if is_duplicate(d, it)), None)
        if dup_doc:
            merged_urls = {**dup_doc.get("urls", {}), **it["urls"]}
            merged_sources = sorted(list(set(dup_doc.get("sources", []) + it["sources"])))
            if merged_urls != dup_doc.get("urls"):
                col.document(dup_doc["id"]).update({"urls": merged_urls, "sources": merged_sources})
                dup_doc["urls"] = merged_urls
                dup_doc["sources"] = merged_sources
                merged_count += 1
            continue

        extra_txt = it.pop("extra_text", "")
        raw_hash = it.pop("raw_hash", "")
        desc = fetch_sreality_detail_text(raw_hash) if raw_hash else f"{it['title']}\n{extra_txt}"
        pros, cons, rule_bonus = analyze_text_signals(f"{it['title']}\n{desc}")

        it.update({
            "description": desc[:3500],
            "pros": pros,
            "cons": cons,
            "rule_bonus": rule_bonus,
            "status": 0,
            "created_at": firestore.SERVER_TIMESTAMP,
        })
        col.document(it["id"]).set(it)
        existing_docs[it["id"]] = it
        new_ids.append(it["id"])
        time.sleep(0.2)

    print(f"Zapsáno {len(new_ids)} nových unikátních domů/chat, sloučeno {merged_count} duplicit z více webů.")

    if not existing_docs:
        return

    by_district = {}
    for d in existing_docs.values():
        by_district.setdefault(d.get("district", "Jiné"), []).append(d["price_per_m2"])
    medians = {k: statistics.median(v) for k, v in by_district.items() if len(v) >= 3}

    for d in existing_docs.values():
        med = medians.get(d.get("district", "Jiné"))
        d["price_diff_pct"] = round(((d["price_per_m2"] - med) / med) * 100, 1) if med else 0.0

    scores = train_and_score(list(existing_docs.values()))

    batch = db.batch()
    ops = 0
    for doc_id, d in existing_docs.items():
        d["ai_score"] = float(scores.get(doc_id, 50.0))
        batch.update(col.document(doc_id), {
            "price_diff_pct": d["price_diff_pct"],
            "ai_score": d["ai_score"],
            "muni_norm": d.get("muni_norm", ""),
        })
        ops += 1
        if ops >= 400:
            batch.commit()
            batch = db.batch()
            ops = 0
    if ops:
        batch.commit()

    fav_districts = {d["district"] for d in existing_docs.values() if d.get("status") == 1}
    email_candidates = [
        existing_docs[nid] for nid in new_ids
        if existing_docs[nid].get("ai_score", 0) >= 65
        or existing_docs[nid].get("district") in fav_districts
    ]
    send_email_digest(email_candidates, fav_districts)


if __name__ == "__main__":
    main()
