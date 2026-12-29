import os
import re
import json
import math
import time
import smtplib
import statistics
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
MAX_PRICE = 4_000_000
IDEAL_PRICE = 3_000_000
PRAHA_LAT, PRAHA_LON = 50.0755, 14.4378
MAX_DRIVE_MINUTES = 95  # Horní hranice cca 1.5 hodiny

# Kraje v Sreality API: 11=Středočeský, 2=Jihočeský, 3=Plzeňský, 5=Ústecký, 6=Liberecký, 7=Královéhradecký, 9=Vysočina
SREALITY_REGIONS = [11, 5, 6, 3, 2, 9, 7]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}

# Klíčová slova pro tvé zadání (studený start + vysvětlitelné štítky na webu)
POSITIVE_PATTERNS = {
    "jednopodlažní / přízemní": r"\b(přízemní|jednopodlažní|1\s*np|bungalov|bez\s*schodů|vstup\s*na\s*zahradu)\b",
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


def estimate_drive_from_prague(lat: float, lon: float) -> tuple[int, int]:
    """Orientační vzdálenost po silnici a čas jízdy do Prahy z GPS souřadnic."""
    if not lat or not lon:
        return 0, 75
    r = 6371.0
    dlat = math.radians(lat - PRAHA_LAT)
    dlon = math.radians(lon - PRAHA_LON)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(PRAHA_LAT)) * math.cos(math.radians(lat)) * math.sin(dlon / 2) ** 2
    air_km = r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    road_km = int(round(air_km * 1.28))  # Koeficient klikatosti silnic
    # Odpočet ~12 km na okraj Prahy + průměrná rychlost 68 km/h kombinací dálnice a okresek
    edge_km = max(5, road_km - 12)
    minutes = int(round((edge_km / 68.0) * 60 + 10))
    return road_km, minutes


def parse_areas(text: str) -> tuple[float, float]:
    """Vytáhne užitnou plochu a plochu pozemku z titulku (např. 'Prodej chalupy 85 m², pozemek 620 m²')."""
    nums = [float(x.replace("\xa0", "").replace(" ", "")) for x in re.findall(r"(\d[\d\s\xa0]*)\s*m[²2]", text.lower())]
    if len(nums) >= 2:
        return nums[0], nums[1]
    if len(nums) == 1:
        return nums[0], 0.0
    return 0.0, 0.0


def extract_district(locality: str) -> str:
    parts = [p.strip() for p in locality.split(",")]
    for p in reversed(parts):
        if "okres" in p.lower():
            return p
    return parts[-1] if parts else "Neznámý okres"


def make_fingerprint(locality: str, usable_m2: float, land_m2: float, lat: float, lon: float) -> str:
    if lat and lon:
        # Zaokrouhlení GPS na ~200 m spolehlivě chytí stejný dům na různých portálech
        return f"gps:{round(lat, 3)}:{round(lon, 3)}|{int(round(usable_m2 / 10.0) * 10)}"
    village = locality.split(",")[0].split("-")[0].strip().lower()
    return f"loc:{village}|{int(round(usable_m2 / 10.0) * 10)}|{int(round(land_m2 / 50.0) * 50)}"


def analyze_text_signals(text: str) -> tuple[list[str], list[str], float]:
    low = text.lower()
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


def fetch_sreality_detail_text(hash_id: str) -> str:
    """Stáhne detailní popis inzerátu ze Srealit pro kontrolu sítí, stavu a podlaží."""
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
            "category_main_cb": 2,          # 2 = Domy (zahrnuje RD, chaty, chalupy)
            "category_sub_cb": "37|33|43",  # 37=Rodinný dům, 33=Chata, 43=Chalupa
            "category_type_cb": 1,          # 1 = Prodej
            "building_condition": "1|2|3|4|9", # Velmi dobrý, Dobrý, Před rek. (obyvatelné), Novostavba, Po rek.
            "czk_price_summary_order2": f"500000|{MAX_PRICE}",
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
            if price <= 100_000 or price > MAX_PRICE:
                continue

            gps = est.get("gps", {})
            lat, lon = gps.get("lat", 0.0), gps.get("lon", 0.0)
            road_km, drive_min = estimate_drive_from_prague(lat, lon)
            if drive_min > MAX_DRIVE_MINUTES:
                continue

            title = est.get("name", "")
            locality = est.get("locality", "")
            usable_m2, land_m2 = parse_areas(title)
            if usable_m2 < 20:
                continue

            seo_loc = est.get("seo", {}).get("locality", "detail")
            detail_url = f"https://www.sreality.cz/detail/prodej/dum/chalupa/{seo_loc}/{hash_id}"
            images = est.get("_links", {}).get("images", [])
            img_url = images[0].get("href") if images else ""

            results.append({
                "id": f"sr_{hash_id}",
                "raw_hash": hash_id,
                "fingerprint": make_fingerprint(locality, usable_m2, land_m2, lat, lon),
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
        time.sleep(0.6)
    return results


def fetch_idnes_reality() -> list[dict]:
    """Lehký HTML scraper iDNES Reality (domy + chaty a chalupy do 4M ve Středočeském a okolních krajích)."""
    results = []
    # Středočeský, Liberecký, Ústecký, Jihočeský, Plzeňský, Vysočina
    urls = [
        f"https://reality.idnes.cz/s/prodej/chaty-chalupy/cena-do-{MAX_PRICE}/stredocesky-kraj/",
        f"https://reality.idnes.cz/s/prodej/domy/cena-do-{MAX_PRICE}/stredocesky-kraj/",
        f"https://reality.idnes.cz/s/prodej/chaty-chalupy/cena-do-{MAX_PRICE}/liberecky-kraj/",
        f"https://reality.idnes.cz/s/prodej/chaty-chalupy/cena-do-{MAX_PRICE}/ustecky-kraj/",
        f"https://reality.idnes.cz/s/prodej/chaty-chalupy/cena-do-{MAX_PRICE}/jihocesky-kraj/",
    ]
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
                item_id = href.rstrip("/").split("/")[-1]
                price_digits = re.sub(r"[^\d]", "", price_el.get_text())
                if not price_digits:
                    continue
                price = int(price_digits)
                if price < 300_000 or price > MAX_PRICE:
                    continue

                title = " ".join(title_el.get_text().split())
                locality = " ".join(loc_el.get_text().split()) if loc_el else ""
                usable_m2, land_m2 = parse_areas(title)
                if usable_m2 < 20:
                    usable_m2 = 65.0  # Orientační fallback, pokud v titulku chybí m2

                img_url = (img_el.get("data-src") or img_el.get("src") or "") if img_el else ""

                results.append({
                    "id": f"idnes_{item_id}",
                    "raw_hash": "",
                    "fingerprint": make_fingerprint(locality, usable_m2, land_m2, 0.0, 0.0),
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
            time.sleep(0.8)
        except Exception as e:
            print(f"[iDNES] Chyba {page_url}: {e}")
    return results


def train_and_score(all_docs: list[dict]) -> dict[str, float]:
    df = pd.DataFrame(all_docs)
    df["description"] = df.get("description", pd.Series("", index=df.index)).fillna("")
    df["price_diff_pct"] = df.get("price_diff_pct", pd.Series(0.0, index=df.index)).fillna(0.0)
    df["rule_bonus"] = df.get("rule_bonus", pd.Series(0.0, index=df.index)).fillna(0.0)
    df["land_m2"] = df.get("land_m2", pd.Series(0.0, index=df.index)).fillna(0.0)

    # Základní skóre podle tvého zadání (cena do 3M, pod mediánem okresu, klíčová slova v textu, kratší dojezd)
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

    # Kombinace: 70 % naučený model z vašich srdíček + 30 % pevné preference ze zadání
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
        diff_str = f"{diff} % vs. okres" if diff is not None else ""
        fav_tag = "⭐ Váš oblíbený region | " if it["district"] in fav_districts else ""
        pros_str = ", ".join(it.get("pros", [])) or "Základní shoda parametrů"
        first_url = next(iter(it["urls"].values()))
        cards_html += f"""
        <div style="border:1px solid #e2e8f0;border-radius:10px;padding:14px;margin-bottom:14px;font-family:sans-serif;">
          <h3 style="margin:0 0 6px 0;">{it['title']} — {it['locality']}</h3>
          <p style="margin:4px 0;color:#1e293b;">
            <strong>{price_fmt} Kč</strong> ({diff_str}) &bull; Dojezd ~{it['drive_min_prague']} min &bull;
            Pozemek: {int(it['land_m2'])} m²
          </p>
          <p style="margin:4px 0;font-size:13px;color:#0f766e;">{fav_tag}Shoda: <strong>{it.get('ai_score', 50)} %</strong> ({pros_str})</p>
          <a href="{first_url}" style="color:#2563eb;font-size:14px;">Otevřít inzerát</a>
        </div>
        """

    html_body = f"""
    <html><body style="font-family:sans-serif;max-width:640px;margin:auto;">
      <h2>Nové domy a chalupy podle vašeho vkusu</h2>
      {cards_html}
      <p><a href="{app_url}">Otevřít vaši nástěnku se srdíčky &rarr;</a></p>
    </body></html>
    """
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(smtp_user, smtp_pass)
        server.sendmail(smtp_user, recipients, msg.as_string())
    print(f"Odeslán e-mail s {len(new_hits)} tipy.")


def main():
    db = init_firestore()
    col = db.collection("listings")

    existing_docs = {doc.id: {"id": doc.id, **doc.to_dict()} for doc in col.stream()}
    scraped = fetch_sreality() + fetch_idnes_reality()
    print(f"Staženo celkem {len(scraped)} kandidátů z portálů.")

    new_ids = []
    for it in scraped:
        if it["id"] in existing_docs:
            continue

        # Kontrola duplicity napříč portály (stejný fingerprint + cena ±5 %)
        dup_doc = next(
            (
                d for d in existing_docs.values()
                if d.get("fingerprint") == it["fingerprint"]
                and abs(d.get("price", 0) - it["price"]) <= it["price"] * 0.05
            ),
            None,
        )
        if dup_doc:
            # Spojení duplicitního inzerátu: přidáme druhý odkaz ke stávající kartě
            merged_urls = {**dup_doc.get("urls", {}), **it["urls"]}
            merged_sources = sorted(list(set(dup_doc.get("sources", []) + it["sources"])))
            col.document(dup_doc["id"]).update({"urls": merged_urls, "sources": merged_sources})
            dup_doc["urls"] = merged_urls
            dup_doc["sources"] = merged_sources
            continue

        # Pouze pro nové unikátní inzeráty ze Srealit dotáhneme plný text popisu
        desc = fetch_sreality_detail_text(it["raw_hash"]) if it["raw_hash"] else it["title"]
        pros, cons, rule_bonus = analyze_text_signals(f"{it['title']}\n{desc}")

        it.pop("raw_hash", None)
        it.update({
            "description": desc[:3500],
            "pros": pros,
            "cons": cons,
            "rule_bonus": rule_bonus,
            "status": 0,  # 0 = nové, 1 = srdíčko, -1 = skryto
            "created_at": firestore.SERVER_TIMESTAMP,
        })
        col.document(it["id"]).set(it)
        existing_docs[it["id"]] = it
        new_ids.append(it["id"])
        time.sleep(0.25)

    if not existing_docs:
        print("Žádné inzeráty v databázi.")
        return

    # Přepočet cenové odchylky za m2 v rámci okresu
    by_district = {}
    for d in existing_docs.values():
        by_district.setdefault(d.get("district", "Jiné"), []).append(d["price_per_m2"])
    medians = {k: statistics.median(v) for k, v in by_district.items() if len(v) >= 3}

    for d in existing_docs.values():
        med = medians.get(d.get("district", "Jiné"))
        d["price_diff_pct"] = round(((d["price_per_m2"] - med) / med) * 100, 1) if med else 0.0

    # Trénování ML modelu na srdíčkách a přepočet skóre všech nabídek
    scores = train_and_score(list(existing_docs.values()))

    batch = db.batch()
    ops = 0
    for doc_id, d in existing_docs.items():
        d["ai_score"] = float(scores.get(doc_id, 50.0))
        batch.update(col.document(doc_id), {
            "price_diff_pct": d["price_diff_pct"],
            "ai_score": d["ai_score"],
        })
        ops += 1
        if ops >= 400:
            batch.commit()
            batch = db.batch()
            ops = 0
    if ops:
        batch.commit()

    # Odvození oblíbených okresů ze srdíček a odeslání e-mailu
    fav_districts = {
        d["district"] for d in existing_docs.values() if d.get("status") == 1
    }
    email_candidates = [
        existing_docs[nid] for nid in new_ids
        if existing_docs[nid].get("ai_score", 0) >= 65
        or existing_docs[nid].get("district") in fav_districts
    ]
    send_email_digest(email_candidates, fav_districts)
    print(f"Hotovo. Nových unikátních: {len(new_ids)}, k notifikaci: {len(email_candidates)}.")


if __name__ == "__main__":
    main()
