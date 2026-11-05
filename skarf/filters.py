"""Reproducible filters for literature used to construct SKARF priors."""

from __future__ import annotations

import calendar
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any


_COHORT_TERMS: dict[str, tuple[str, ...]] = {
    "ADNI": ("ADNI", "Alzheimer's Disease Neuroimaging Initiative"),
    "METABRIC": ("METABRIC", "Molecular Taxonomy of Breast Cancer International Consortium"),
    "NKI70": ("NKI70", "Netherlands Cancer Institute"),
}
_MONTHS = {name.lower(): month for month in range(1, 13)
           for name in (calendar.month_abbr[month], calendar.month_name[month])}


def _iso_date(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD)")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid ISO date") from exc
    return value


def _month_number(value: str | None) -> int | None:
    if not value:
        return None
    value = value.strip().lower()
    if value.isdigit():
        month = int(value)
        return month if 1 <= month <= 12 else None
    return _MONTHS.get(value) or _MONTHS.get(value[:3])


def _date_interval(node: ET.Element) -> tuple[date, date, str] | None:
    year_text = node.findtext("Year")
    month_text = node.findtext("Month")
    if not year_text:
        medline_date = node.findtext("MedlineDate", default="")
        match = re.search(r"\b(?:18|19|20)\d{2}\b", medline_date)
        if match:
            year_text = match.group()
            month_match = re.search(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b", medline_date, re.I)
            if month_match:
                month_text = month_match.group()
    if not year_text or not year_text.isdigit():
        return None
    year = int(year_text)
    if not 1 <= year <= 9999:
        return None
    month = _month_number(month_text)
    if month is None:
        return date(year, 1, 1), date(year, 12, 31), "year"
    day_text = node.findtext("Day")
    if day_text and day_text.isdigit():
        try:
            exact = date(year, month, int(day_text))
        except ValueError:
            return None
        return exact, exact, "day"
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1]), "month"


def publication_date(article: ET.Element) -> dict[str, str | None]:
    """Return the earliest reported public date, including its precision.

    Received/accepted dates are excluded because they do not establish when
    a paper became available. An interval records uncertainty when PubMed only
    supplies a month or year.
    """
    nodes = list(article.findall("./MedlineCitation/Article/ArticleDate"))
    nodes += list(article.findall("./MedlineCitation/Article/Journal/JournalIssue/PubDate"))
    nodes += [node for node in article.findall("./PubmedData/History/PubMedPubDate")
              if node.attrib.get("PubStatus", "").lower() in {"epublish", "ppublish", "aheadofprint"}]
    intervals = [parsed for node in nodes if (parsed := _date_interval(node)) is not None]
    if not intervals:
        return {"publication_date": None, "publication_date_latest": None,
                "publication_date_precision": None}
    first, last, precision = min(intervals, key=lambda item: (item[0], item[1]))
    return {"publication_date": first.isoformat(), "publication_date_latest": last.isoformat(),
            "publication_date_precision": precision}


@dataclass(frozen=True)
class LiteratureFilter:
    """Optional exclusions applied before LLM verification.

    Date bounds are inclusive. An article with only a year/month is retained
    only when its entire possible publication interval lies within the bounds.
    """

    exclude_cohort_mentions: bool = False
    cohort_terms: tuple[str, ...] = ()
    published_from: str | None = None
    published_until: str | None = None

    def __post_init__(self) -> None:
        start = _iso_date(self.published_from, "published_from")
        end = _iso_date(self.published_until, "published_until")
        if start and end and start > end:
            raise ValueError("published_from must be on or before published_until")
        terms = tuple(dict.fromkeys(str(term).strip() for term in self.cohort_terms if str(term).strip()))
        object.__setattr__(self, "cohort_terms", terms)
        if self.exclude_cohort_mentions and not terms:
            raise ValueError("cohort_terms are required when excluding cohort mentions")

    @classmethod
    def for_dataset(cls, dataset: str, *, exclude_cohort_mentions: bool = False,
                    cohort_terms: tuple[str, ...] | list[str] | None = None,
                    published_from: str | None = None,
                    published_until: str | None = None) -> "LiteratureFilter":
        dataset = str(dataset).upper()
        defaults = ("TCGA", "The Cancer Genome Atlas", "Cancer Genome Atlas") if dataset.startswith("TCGA") else _COHORT_TERMS.get(dataset, ())
        return cls(exclude_cohort_mentions=exclude_cohort_mentions,
                   cohort_terms=tuple(defaults if cohort_terms is None else cohort_terms),
                   published_from=published_from, published_until=published_until)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["cohort_terms"] = list(self.cohort_terms)
        return value

    def cache_key(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]

    def apply_query(self, query: str) -> str:
        if not self.exclude_cohort_mentions:
            return query
        terms = " OR ".join(f'"{term.replace(chr(34), "")}"[Title/Abstract]' for term in self.cohort_terms)
        return f"({query}) AND NOT ({terms})"

    def esearch_date_params(self) -> dict[str, str]:
        if not (self.published_from or self.published_until):
            return {}
        params = {"datetype": "pdat"}
        if self.published_from:
            params["mindate"] = self.published_from.replace("-", "/")
        if self.published_until:
            params["maxdate"] = self.published_until.replace("-", "/")
        return params

    def rejection_reason(self, article: dict[str, str]) -> str | None:
        if self.exclude_cohort_mentions:
            text = f"{article.get('title', '')} {article.get('abstract', '')}"
            for term in self.cohort_terms:
                if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.I):
                    return "cohort_mention"
        if self.published_from or self.published_until:
            first = article.get("publication_date")
            last = article.get("publication_date_latest") or first
            if not first or not last:
                return "missing_publication_date"
            if self.published_from and first < self.published_from:
                return "before_publication_range"
            if self.published_until and last > self.published_until:
                return "after_publication_range"
        return None
