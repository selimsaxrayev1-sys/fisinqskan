"""Ekran şəklindən SMS mətnini çıxarmaq (Tesseract OCR, Azərbaycan + ingilis dili)."""
import re

from PIL import Image, ImageChops, ImageOps

LATIN = re.compile(r"[A-Za-zÇçƏəĞğİıÖöŞşÜü]")
CYR = re.compile(r"[А-Яа-яЁё]")
UI_WORDS = {"mesaj", "sms", "imessage", "text message"}


def prepare(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    r, g, b = img.split()
    small = img.convert("L").resize((50, 50))
    dark = sum(small.tobytes()) / 2500 < 110
    if dark:  # qaranlıq rejim: ağ mətn və mavi link ən parlaq kanaldadır
        gray = ImageOps.invert(ImageChops.lighter(ImageChops.lighter(r, g), b))
    else:  # işıqlı rejim: qara mətn və mavi link ən tünd kanaldadır
        gray = ImageChops.darker(ImageChops.darker(r, g), b)
    if gray.width < 1500:
        scale = 2 if gray.width >= 600 else 3
        gray = gray.resize((gray.width * scale, gray.height * scale), Image.LANCZOS)
    return ImageOps.autocontrast(gray)


def clean(text: str) -> str:
    keep = []
    for line in text.splitlines():
        s = line.strip()
        lat = len(LATIN.findall(s))
        if lat < 3 or len(CYR.findall(s)) > lat or s.lower().strip(" >") in UI_WORDS:
            if keep and keep[-1] != "":
                keep.append("")
            continue
        keep.append(s)
    out = "\n".join(keep).strip()
    return re.sub(r"\n{3,}", "\n\n", out)


def image_to_text(img: Image.Image) -> str:
    import pytesseract
    raw = pytesseract.image_to_string(prepare(img), lang="aze+eng", config="--psm 3")
    return clean(raw)
