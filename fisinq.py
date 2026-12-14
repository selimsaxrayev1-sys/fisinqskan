"""FişinqSkan: ümumi funksiyalar (məlumatların yüklənməsi, model, qaydalar)."""
import csv
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

DATA_DIR = Path(__file__).parent / "data"
AZ_WEIGHT = 5.0  # Azərbaycan dilli nümunələr azdır, ona görə çəkisi artırılır

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:az|com|net|org|info|xyz|top|click|cc|site|win|online|ru|io|me|ly|link)\b(?:/\S*)?)",
    re.IGNORECASE,
)


def preprocess(text: str) -> str:
    t = str(text).lower()
    t = URL_RE.sub(lambda m: " __url__ " + m.group(0) + " ", t)
    t = re.sub(r"\d", "0", t)
    return t


def load_data() -> pd.DataFrame:
    uci = pd.read_csv(DATA_DIR / "sms_spam_uci.tsv", sep="\t", header=None, names=["label", "text"], quoting=csv.QUOTE_NONE)
    uci["y"] = (uci["label"] == "spam").astype(int)
    uci["source"] = "uci"
    uci["lang"] = "en"
    az = pd.read_csv(DATA_DIR / "az_sms.csv")
    az["y"] = (az["label"] == "fraud").astype(int)
    az["source"] = "az_" + az["source"]
    az["lang"] = "az"
    return pd.concat([uci[["text", "y", "source", "lang"]], az[["text", "y", "source", "lang"]]], ignore_index=True)


def sample_weights(df: pd.DataFrame):
    return df["lang"].map({"en": 1.0, "az": AZ_WEIGHT}).values


def build_model(clf=None) -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=preprocess, ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=preprocess, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    if clf is None:
        clf = LogisticRegression(C=10, class_weight="balanced", max_iter=3000)
    return Pipeline([("feats", feats), ("clf", clf)])


# ---------------- Qaydalara əsaslanan izahlar ----------------
OFFICIAL_DOMAINS = {
    "kapitalbank.az", "birbank.az", "abb-bank.az", "bankrespublika.az", "pashabank.az",
    "azerpost.az", "azercell.com", "bakcell.com", "nar.az", "e-taxes.gov.az", "asan.gov.az",
    "gov.az", "tap.az", "wolt.com", "bolt.eu",
}
BRANDS = ["kapital", "birbank", "abb", "respublika", "pasha", "azerpo", "az-po", "azerpost", "pocht", "poct",
          "azercell", "bakcell", "nar-", "asan", "gov", "e-taxes", "tap-az", "wolt", "bolt", "olx", "insta"]
RISKY_TLDS = (".xyz", ".top", ".click", ".cc", ".site", ".win", ".info", ".online", ".link")
SHORTENERS = ("bit.ly", "t.me", "wa.me", "tinyurl", "cutt.ly")

URGENCY = ["təcili", "dərhal", "24 saat", "48 saat", "2 saat", "bu gün", "yalnız bu gün", "bloklan", "silinəcək",
           "bağlanacaq", "dondurul", "kəsiləcək", "cərimə", "məhkəmə", "qaytarılacaq", "məhv", "müddəti bitir",
           "urgent", "immediately", "now", "expire"]
PRIZE = ["qazandınız", "qazandı", "hədiyyə", "mükafat", "bonus", "pulsuz", "lotereya", "tiraj", "qalib", "təbrik",
         "cashback", "zəmanətli", "won", "winner", "prize", "free", "claim", "cash"]
SENSITIVE = ["cvv", "pin", "şifrə", "parol", "kart nömrə", "kartın nömrə", "16 rəqəm", "3 rəqəm", "arxasındakı",
             "kart məlumat", "kartınızın məlumat", "şəxsiyyət məlumat", "istifadəçi adı", "kodu bizə", "kodu deyin",
             "kodu göndərin", "kodu yazın", "kodu əməkdaş", "kodu bu nömrəyə", "rəqəmli kodu", "məlumatlarınızı təsdiq",
             "məlumatlarınızı yenil", "məlumatlarını təsdiq", "məlumatlarını daxil", "password", "account details"]
PAYMENT = ["ödəyin", "rüsum", "köçürün", "bu karta", "karta at", "xidmət haqqı", "komissiya", "ödəniş edin", "pulu köçür"]
PROTECTIVE = ["heç kimə", "heç kimlə", "heç vaxt", "soruşmur"]


def _has(t, words):
    return [w for w in words if re.search(r"(?<!\w)" + re.escape(w), t)]


def explain(text: str):
    """Mesajdakı şübhəli əlamətləri qaytarır: [(çəki, izah)]."""
    t = str(text).lower()
    reasons = []
    urls = [u.lower() for u in URL_RE.findall(t)]
    if urls:
        reasons.append((1, "Mesajda link var: " + ", ".join(urls[:3])))
        for u in urls:
            host = re.sub(r"^https?://", "", u).split("/")[0].removeprefix("www.")
            official = any(host == d or host.endswith("." + d) for d in OFFICIAL_DOMAINS)
            if not official and any(b in host for b in BRANDS):
                reasons.append((3, f"Linkdə rəsmi qurumun adı təqlid olunur, amma domen rəsmi deyil: {host}"))
            if host.endswith(RISKY_TLDS):
                reasons.append((2, f"Linkin domen sonluğu tez-tez fırıldaqda istifadə olunur: {host}"))
            if any(s in host for s in SHORTENERS):
                reasons.append((2, f"Qısaldılmış və ya messencer linki: {host}"))
            if u.startswith("http://"):
                reasons.append((1, "Link qorunmayan (http://) bağlantıdır"))
    protective = bool(_has(t, PROTECTIVE))
    sens = _has(t, SENSITIVE)
    if sens and not protective:
        reasons.append((3, "Kart, PIN, şifrə və ya SMS kodu kimi gizli məlumat istənilir"))
    urg = _has(t, URGENCY)
    if urg:
        reasons.append((2, "Təcililik və ya təhdid ifadələri: " + ", ".join(urg[:4])))
    prize = _has(t, PRIZE)
    if prize:
        reasons.append((2, "Hədiyyə, uduş və ya pulsuz təklif vədi: " + ", ".join(prize[:4])))
    pay = _has(t, PAYMENT)
    if pay:
        reasons.append((2, "Pul ödəmək və ya köçürmək tələbi: " + ", ".join(pay[:3])))
    if re.search(r"\b\d{4}\s?(x{4}|\d{4})\s?(x{4}|\d{4})\s?(x{4}|\d{4})\b", t):
        reasons.append((2, "Mesajda kart nömrəsi var (pul köçürmə tələbi ola bilər)"))
    if protective and not urls:
        reasons.append((-1, "Mesajda kodun heç kimə deyilməməsi barədə xəbərdarlıq var (rəsmi mesajlara xasdır)"))
    return reasons


def verdict(prob: float, reasons):
    score = sum(w for w, _ in reasons)
    if prob >= 0.5:
        return "fraud"
    if prob >= 0.3 or score >= 5:
        return "suspicious"
    return "safe"
