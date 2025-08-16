import os
import re
import time
import math
import json
import datetime as dt
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Iterable

import requests
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import pandas as pd
import numpy as np
from slugify import slugify
from tqdm import tqdm

import plotly.express as px
import plotly.io as pio

# ---------- CONFIG ----------
BASE_URL = "https://www.aziza.tn"
OUTPUT_DIR = "data"
REPORT_DIR = "reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Throttle (be polite!)
REQUEST_DELAY_SEC = 1.0

HEADERS = {
    "User-Agent": "AzizaScraper/1.0 (+for academic analysis; contact: your_email@example.com)",
    "Accept-Language": "fr,en;q=0.8",
}

# Category start URLs to crawl (extend this list as needed).
# Tip: open aziza.tn, navigate to a category, copy the URL, paste here.
START_CATEGORY_URLS = [
    # Examples (replace/extend with real category URLs you need)
    # f"{BASE_URL}/96-boissons",
    # f"{BASE_URL}/37-epicerie-sale",
    # f"{BASE_URL}/30-laits-et-yaourts",
    # f"{BASE_URL}/106-hygiene-beaute",
]

# CSS selectors (update if site structure changes)
SELECTORS = {
    "product_card": "div.product-miniature",    # container for each product in listings
    "name": "h3.product-title a",
    "price": "div.product-price-and-shipping span.price",        # current display price
    "regular_price": "div.product-price-and-shipping span.regular-price",  # crossed-out price when discounted
    "promo_flag": ".product-flags .discount, .product-flags .sale, .product-flags .new",
    "availability": ".product-availability, .availability",
    "next_page": "a.next, li.pagination-next a",
    "breadcrumb": "nav.breadcrumb ol li a",
}

# ---------- MODELS ----------
@dataclass
class ProductRecord:
    scrape_date: str
    category_url: str
    product_url: str
    product_name: str
    breadcrumb: str
    category_lvl1: str
    category_lvl2: str
    category_lvl3: str
    price: Optional[float]
    regular_price: Optional[float]
    discount_pct: Optional[float]
    availability: str
    promo_flags: str
    sku: str

# ---------- HELPERS ----------
class HTTPError(Exception):
    pass

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8),
       retry=retry_if_exception_type(HTTPError))
def get_html(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=20)
    if not resp.ok:
        raise HTTPError(f"Bad status {resp.status_code} for {url}")
    return resp.text

def sleep():
    time.sleep(REQUEST_DELAY_SEC)

def to_soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")

def clean_text(x: Optional[str]) -> str:
    if not x:
        return ""
    x = re.sub(r"\s+", " ", x).strip()
    return x

def parse_price_to_float(text: str) -> Optional[float]:
    """
    Convert price like '12,500 DT' or '12.500,000 TND' to float.
    Strategy:
      - remove currency words/symbols
      - keep digits, commas, dots
      - assume comma is decimal if both present (EU style)
    """
    if not text:
        return None
    t = text.lower()
    t = re.sub(r"(tnd|dt|dinar|dinars)", "", t)
    t = re.sub(r"[^\d,\.]", "", t)

    if t.count(",") > 0 and t.count(".") > 0:
        # Likely thousands sep '.' and decimal ','
        t = t.replace(".", "").replace(",", ".")
    else:
        # If only comma, treat as decimal separator
        if "," in t and "." not in t:
            t = t.replace(",", ".")
        # else only dot -> already decimal separator
    try:
        return float(t)
    except ValueError:
        return None

def pct_discount(current: Optional[float], regular: Optional[float]) -> Optional[float]:
    if current is None or regular is None or regular <= 0:
        return None
    disc = 100.0 * (1.0 - (current / regular))
    # Filter absurd values
    if disc < -5 or disc > 95:
        return None
    return round(disc, 2)

def extract_breadcrumb(soup: BeautifulSoup) -> str:
    crumbs = [clean_text(a.get_text()) for a in soup.select(SELECTORS["breadcrumb"])]
    # ignore trailing "Accueil" or duplicates
    crumbs = [c for c in crumbs if c and c.lower() != "accueil"]
    return " > ".join(crumbs)

def split_hierarchy(breadcrumb: str) -> (str, str, str):
    parts = [p.strip() for p in breadcrumb.split(">") if p.strip()]
    lv1 = parts[0] if len(parts) > 0 else ""
    lv2 = parts[1] if len(parts) > 1 else ""
    lv3 = parts[2] if len(parts) > 2 else ""
    return lv1, lv2, lv3

def guess_sku(url: str, name: str) -> str:
    # Heuristic SKU: slug(name) + last path id if present
    slug = slugify(name)[:60]
    tail = url.rstrip("/").split("/")[-1]
    tail = re.sub(r"[^\w\-]", "", tail)
    return f"{slug}-{tail}"[:80]

# ---------- SCRAPER ----------
def scrape_category(category_url: str) -> List[Dict]:
    """
    Crawl a single category (handle pagination), return list of raw product dicts.
    """
    results = []
    page_url = category_url
    visited = set()

    while page_url and page_url not in visited:
        visited.add(page_url)
        try:
            html = get_html(page_url)
        except Exception as e:
            print(f"[WARN] Skipping page due to error: {e}")
            break

        soup = to_soup(html)

        # Page-level breadcrumb used for category hierarchy
        page_breadcrumb = extract_breadcrumb(soup)

        product_cards = soup.select(SELECTORS["product_card"])
        if not product_cards:
            # Some themes wrap in <article> or other tag; try a fallback
            product_cards = soup.select("article.product-miniature, div.js-product")
        for card in product_cards:
            # Name + URL
            a = card.select_one(SELECTORS["name"]) or card.select_one("a.product-title, h2 a, h3 a")
            name = clean_text(a.get_text()) if a else ""
            url = a["href"] if a and a.has_attr("href") else ""

            # Price & crossed-out price (if discounted)
            price_el = card.select_one(SELECTORS["price"])
            reg_price_el = card.select_one(SELECTORS["regular_price"])

            price_text = clean_text(price_el.get_text()) if price_el else ""
            reg_price_text = clean_text(reg_price_el.get_text()) if reg_price_el else ""

            # Availability
            avail_el = card.select_one(SELECTORS["availability"])
            availability = clean_text(avail_el.get_text()) if avail_el else ""

            # Promo flags (e.g., "-15%", "Promo", "Nouveau")
            flags = [clean_text(f.get_text()) for f in card.select(SELECTORS["promo_flag"])]
            promo_flags = ", ".join([f for f in flags if f])

            # Build raw object
            results.append({
                "product_name": name,
                "product_url": url,
                "price_text": price_text,
                "regular_price_text": reg_price_text,
                "availability_text": availability,
                "promo_flags": promo_flags,
                "page_breadcrumb": page_breadcrumb,
                "category_url": category_url,
            })

        # Next page
        next_a = soup.select_one(SELECTORS["next_page"])
        if next_a and next_a.has_attr("href"):
            href = next_a["href"]
            page_url = href if href.startswith("http") else BASE_URL + href
        else:
            page_url = None

        sleep()

    return results

def scrape_all(start_urls: Iterable[str]) -> pd.DataFrame:
    rows = []
    scraped_on = dt.date.today().isoformat()

    for url in tqdm(start_urls, desc="Categories"):
        try:
            raw = scrape_category(url)
        except Exception as e:
            print(f"[WARN] Skipping category {url} due to error: {e}")
            continue

        for r in raw:
            # Clean and transform row-level fields now (lightweight)
            price = parse_price_to_float(r["price_text"])
            regular_price = parse_price_to_float(r["regular_price_text"])
            discount = pct_discount(price, regular_price)

            breadcrumb = r["page_breadcrumb"]
            c1, c2, c3 = split_hierarchy(breadcrumb)

            availability_norm = normalize_availability(r["availability_text"])
            sku = guess_sku(r["product_url"] or r["product_name"], r["product_name"])

            rows.append(asdict(ProductRecord(
                scrape_date=scraped_on,
                category_url=r["category_url"],
                product_url=r["product_url"],
                product_name=standardize_name(r["product_name"]),
                breadcrumb=breadcrumb,
                category_lvl1=standardize_category(c1),
                category_lvl2=standardize_category(c2),
                category_lvl3=standardize_category(c3),
                price=price,
                regular_price=regular_price,
                discount_pct=discount,
                availability=availability_norm,
                promo_flags=r["promo_flags"],
                sku=sku,
            )))

    df = pd.DataFrame(rows)
    return df

# ---------- STANDARDIZATION ----------
def standardize_name(name: str) -> str:
    n = name.strip()
    # unify spacing & casing (keep brand capitalization as-is mostly)
    n = re.sub(r"\s+", " ", n)
    # remove duplicate spaces around dashes
    n = re.sub(r"\s*-\s*", " - ", n)
    return n

def standardize_category(cat: str) -> str:
    c = cat.strip()
    c = re.sub(r"\s+", " ", c)
    # map common variants (extend as needed)
    mapping = {
        "Epicerie salée": "Épicerie salée",
        "Laits et yaourts": "Laits & Yaourts",
        "Hygiène & beauté": "Hygiène et beauté",
        "Boissons": "Boissons",
    }
    return mapping.get(c, c)

def normalize_availability(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["épuisé", "indisponible", "rupture", "stock out", "out of stock"]):
        return "Out of stock"
    if any(k in t for k in ["en stock", "disponible", "stock", "in stock"]):
        return "In stock"
    return "Unknown"

# ---------- EDA & VISUALS ----------
def analyze_and_visualize(df: pd.DataFrame) -> None:
    if df.empty:
        print("[INFO] No data scraped; nothing to analyze.")
        return

    # Save raw/clean CSV
    csv_path = os.path.join(OUTPUT_DIR, "aziza_products.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved cleaned data → {csv_path}")

    # Basic aggregates
    # 1) Average price by Category L1/L2
    grp_l1 = (
        df.dropna(subset=["price"])
          .groupby("category_lvl1", dropna=False)["price"]
          .agg(["count", "mean", "median"])
          .reset_index()
          .sort_values("mean", ascending=False)
    )
    grp_l2 = (
        df.dropna(subset=["price"])
          .groupby(["category_lvl1", "category_lvl2"], dropna=False)["price"]
          .agg(["count", "mean", "median"])
          .reset_index()
          .sort_values("mean", ascending=False)
    )

    # 2) Discount analysis
    disc = df.dropna(subset=["discount_pct"])
    disc_summary = (
        disc.groupby("category_lvl1")["discount_pct"]
            .agg(["count", "mean", "median", "max"])
            .reset_index()
            .sort_values("mean", ascending=False)
    )

    # 3) Availability shares
    avail = (
        df.groupby(["category_lvl1", "availability"])["sku"]
          .count()
          .reset_index(name="count")
    )

    # 4) Time series (requires multiple runs/days; still plot counts by scrape_date)
    per_day = df.groupby(["scrape_date", "category_lvl1"])["sku"].count().reset_index(name="count")

    # --- Plotly charts ---
    figs = []

    if not grp_l1.empty:
        fig1 = px.bar(
            grp_l1.head(25),
            x="category_lvl1", y="mean",
            hover_data=["count", "median"],
            title="Average Price by Category (Level 1) — Top 25",
        )
        figs.append(fig1)

    if not grp_l2.empty:
        top_l2 = grp_l2.groupby("category_lvl2")["count"].sum().sort_values(ascending=False).head(25).index
        fig2 = px.bar(
            grp_l2[grp_l2["category_lvl2"].isin(top_l2)],
            x="category_lvl2", y="mean", color="category_lvl1",
            hover_data=["count", "median"],
            title="Average Price by Subcategory (Level 2) — Top 25 by Coverage",
        )
        figs.append(fig2)

    if not disc.empty:
        fig3 = px.histogram(
            disc,
            x="discount_pct", nbins=30, marginal="box",
            color="category_lvl1",
            title="Distribution of Discounts (%)",
        )
        figs.append(fig3)

        disc_top = disc_summary.head(25)
        fig3b = px.bar(
            disc_top, x="category_lvl1", y="mean",
            hover_data=["count", "median", "max"],
            title="Average Discount by Category (Level 1)",
        )
        figs.append(fig3b)

    if not avail.empty:
        fig4 = px.bar(
            avail, x="category_lvl1", y="count", color="availability",
            barmode="stack",
            title="Availability by Category (Stacked Count)",
        )
        figs.append(fig4)

    if not per_day.empty:
        fig5 = px.line(
            per_day.sort_values("scrape_date"),
            x="scrape_date", y="count", color="category_lvl1",
            markers=True,
            title="Scraped Product Count over Time (by Category L1)",
        )
        figs.append(fig5)

    # Save HTML report
    html_path = os.path.join(REPORT_DIR, "aziza_eda_report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("<html><head><meta charset='utf-8'><title>Aziza EDA Report</title></head><body>\n")
        f.write("<h1>Aziza.tn — Product EDA Report</h1>\n")
        f.write("<p>This report is generated from the latest scrape. Run the script on different days to accumulate time-based insights.</p>")
        # Quick table snapshots
        f.write("<h2>Average Price by Category (L1)</h2>")
        f.write(grp_l1.to_html(index=False))
        f.write("<h2>Average Price by Subcategory (L2)</h2>")
        f.write(grp_l2.head(200).to_html(index=False))
        f.write("<h2>Discount Summary (L1)</h2>")
        f.write(disc_summary.to_html(index=False))
        f.write("<h2>Availability (Counts)</h2>")
        f.write(avail.to_html(index=False))
        f.write("<h2>Charts</h2>")
        for i, fig in enumerate(figs, 1):
            f.write(f"<h3>Figure {i}</h3>")
            f.write(fig.to_html(full_html=False, include_plotlyjs="cdn"))
        f.write("</body></html>")
    print(f"[OK] Saved Plotly report → {html_path}")

# ---------- MAIN ----------
def main():
    if not START_CATEGORY_URLS:
        print("[INFO] No start category URLs configured.")
        print("→ Edit START_CATEGORY_URLS in this script and add category pages from aziza.tn you want to analyze.")
        return

    df = scrape_all(START_CATEGORY_URLS)

    # Post-scrape cleaning: drop empty names/urls, deduplicate SKUs within scrape_date
    if not df.empty:
        df = df[~df["product_name"].eq("")]
        df = df[~df["product_url"].eq("")]
        df["sku"] = df["sku"].fillna(df["product_url"]).fillna(df["product_name"])
        df = df.drop_duplicates(subset=["scrape_date", "sku"])

    analyze_and_visualize(df)

if __name__ == "__main__":
    main()
