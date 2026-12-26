"""
Web Scraper for Indian E-commerce Reviews (Flipkart & Snapdeal).
Uses BeautifulSoup to extract customer review texts and star ratings from mobile and electronics listings.
Respects rate-limiting, error fallbacks, and max review extraction constraints.
"""

from __future__ import annotations
import time
import random
import logging
from typing import List, Dict, Any, Optional
import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0"
]


class EcommerceReviewScraper:
    """
    Extracts customer reviews and star ratings from Flipkart and Snapdeal listing URLs.
    Extracts: review_text, star_rating, title, and timestamp if available.
    """

    def __init__(self, delay_range: tuple = (1.0, 2.5), timeout: int = 10):
        self.delay_range = delay_range
        self.timeout = timeout
        self.session = requests.Session()

    def _get_headers(self) -> Dict[str, str]:
        return {
            "User-Agent": random.choice(USER_AGENTS),
            "Accept-Language": "en-US,en;q=0.9,hi;q=0.8",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Referer": "https://www.google.com/"
        }

    def scrape_flipkart_product_reviews(
        self,
        product_url: str,
        max_reviews: int = 1000
    ) -> List[Dict[str, Any]]:
        """
        Scrapes product reviews from Flipkart product review pagination pages.
        Extracts review text and star rating.
        """
        reviews: List[Dict[str, Any]] = []
        page = 1
        base_url = product_url.split("&page=")[0] if "&page=" in product_url else product_url

        logger.info(f"Initiating Flipkart review scrape (Target: up to {max_reviews} reviews)...")

        while len(reviews) < max_reviews:
            separator = "&" if "?" in base_url else "?"
            paginated_url = f"{base_url}{separator}page={page}"
            try:
                response = self.session.get(paginated_url, headers=self._get_headers(), timeout=self.timeout)
                if response.status_code != 200:
                    logger.warning(f"Page {page} returned status {response.status_code}. Stopping pagination.")
                    break

                soup = BeautifulSoup(response.content, "html.parser")

                # Flipkart review card selectors (covers modern and legacy CSS layouts)
                review_cards = soup.select("div.cPHDOP, div._27M-vq, div._1AtVbE")
                page_found = 0

                for card in review_cards:
                    # Rating extraction (usually in a div with text 1-5 and star)
                    rating_elem = card.select_one("div.XQDdHH, div._3LWZlK, div._1lRcqv")
                    # Review text extraction
                    text_elem = card.select_one("div.ZmyHeo div, div.t-ZTKy div, div._2-N8zT")
                    # Review title
                    title_elem = card.select_one("p._2NsDsF, p._2-N8zT")

                    if not text_elem and not rating_elem:
                        continue

                    review_text = text_elem.get_text(separator=" ", strip=True) if text_elem else ""
                    if not review_text and title_elem:
                        review_text = title_elem.get_text(strip=True)

                    if not review_text:
                        continue

                    star_rating = 0.0
                    if rating_elem:
                        try:
                            star_rating = float(rating_elem.get_text(strip=True).replace("★", ""))
                        except ValueError:
                            star_rating = 0.0

                    reviews.append({
                        "source": "Flipkart",
                        "raw_text": review_text,
                        "star_rating": star_rating,
                        "page": page
                    })
                    page_found += 1
                    if len(reviews) >= max_reviews:
                        break

                logger.info(f"Page {page}: Extracted {page_found} reviews (Total collected: {len(reviews)}/{max_reviews})")

                if page_found == 0:
                    # No more reviews found on this page
                    break

                page += 1
                time.sleep(random.uniform(*self.delay_range))

            except Exception as e:
                logger.error(f"Error scraping page {page}: {e}")
                break

        return reviews

    def scrape_snapdeal_reviews(
        self,
        product_url: str,
        max_reviews: int = 1000
    ) -> List[Dict[str, Any]]:
        """
        Extracts customer reviews and star ratings from Snapdeal product listing pages.
        """
        reviews: List[Dict[str, Any]] = []
        try:
            response = self.session.get(product_url, headers=self._get_headers(), timeout=self.timeout)
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, "html.parser")
                # Snapdeal review containers
                review_containers = soup.select("div.user-review, div.commentlist")
                for item in review_containers:
                    text_elem = item.select_one("p._reviewContent, div.head")
                    rating_elem = item.select_one("div.rating, span.avrg-rating")

                    if text_elem:
                        review_text = text_elem.get_text(separator=" ", strip=True)
                        star_val = 0.0
                        if rating_elem:
                            try:
                                star_val = float(rating_elem.get_text(strip=True).split()[0])
                            except Exception:
                                star_val = 0.0

                        reviews.append({
                            "source": "Snapdeal",
                            "raw_text": review_text,
                            "star_rating": star_val
                        })
                        if len(reviews) >= max_reviews:
                            break
        except Exception as e:
            logger.error(f"Snapdeal scraping error: {e}")

        return reviews
