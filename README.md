# FişinqSkan

Azərbaycan dilində fırıldaqçı (fişinq) SMS-lərin maşın öyrənməsi ilə aşkarlanması. "Sabahın alimləri" 2026 layihəsi.

Veb-tətbiq: SMS mətnini yapışdırın, tətbiq onu **Fırıldaq**, **Şübhəli** və ya **Təhlükəsiz** kimi qiymətləndirir, fırıldaq ehtimalını və səbəbləri göstərir.

## Fayllar
- `app.py` — Streamlit veb-tətbiqi
- `ocr.py` — ekran şəklindən mətnin oxunması (Tesseract OCR, `packages.txt` ilə quraşdırılır)
- `fisinq.py` — model (TF-IDF + Logistik Reqressiya) və qaydalara əsaslanan izahlar
- `train_eval.py` — eksperiment: 3 modelin müqayisəsi, 5 qatlı çarpaz yoxlama, nəticələr `metrics.json`-a yazılır
- `data/sms_spam_uci.tsv` — UCI SMS Spam Collection (Almeida & Hidalgo, 2011), CC BY 4.0, https://doi.org/10.24432/C5CC84
- `data/az_sms.csv` — Azərbaycan dilli SMS-lər (`source=real`: real SMS-lərdən köçürülüb; `source=synthetic`: müəllif tərəfindən hazırlanıb)

## Kompüterdə işə salmaq
```
pip install -r requirements.txt
python train_eval.py      # nəticələri yeniləmək üçün
streamlit run app.py
```

## Yeni real SMS əlavə etmək
`data/az_sms.csv` faylına yeni sətir əlavə edin (`label`: `fraud` və ya `safe`, `source`: `real`), sonra `python train_eval.py` işə salın. Tətbiq hər açılışda modeli yenidən öyrədir.
