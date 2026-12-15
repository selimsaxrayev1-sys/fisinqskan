import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from fisinq import build_model, explain, load_data, sample_weights, verdict

st.set_page_config(page_title="FişinqSkan — fırıldaqçı SMS yoxlayıcısı", page_icon="🛡️", layout="centered")


@st.cache_resource(show_spinner="Model öyrədilir (ilk açılışda ~20 saniyə)...")
def get_model():
    df = load_data()
    m = build_model()
    m.fit(df["text"], df["y"], clf__sample_weight=sample_weights(df))
    return m


def top_words(model, text, k=6):
    """Model qərarına ən çox təsir edən sözlər (yalnız söz xüsusiyyətləri)."""
    word_vec = model.named_steps["feats"].transformer_list[0][1]
    n_word = len(word_vec.vocabulary_)
    coef = model.named_steps["clf"].coef_[0][:n_word]
    x = word_vec.transform([text]).toarray()[0]
    contrib = x * coef
    names = word_vec.get_feature_names_out()
    idx = np.argsort(contrib)[::-1]
    return [(names[i], contrib[i]) for i in idx[:k] if contrib[i] > 0.05 and names[i] != "__url__"]


EXAMPLES = {
    "Saxta bank SMS-i": "Hörmətli müştəri! Kartınızda şübhəli əməliyyat aşkar edilib. Kartınızı aktiv saxlamaq üçün məlumatlarınızı təsdiqləyin: https://bank-respublika.info",
    "Saxta poçt SMS-i": "Hörmətli müştəri! Bağlamanız gömrük yoxlaması üçün saxlanılıb. Rüsumu ödəmək üçün 24 saat ərzində keçid edin: https://azerposttrack.cc/az",
    "Bank təsdiq kodu": "Kodunuz: 4821. Bu kodu heç kimə deməyin, bank əməkdaşları kodu soruşmur.",
    "Adi mesaj": "Salam, sabah dərs saat 9-da başlayır, kitabları unutma.",
}

def show_result(text):
    model = get_model()
    prob = float(model.predict_proba([text])[0, 1])
    reasons = explain(text)
    v = verdict(prob, reasons)
    if v == "fraud":
        st.error("### 🚨 FIRILDAQ — bu SMS fırıldaqçı mesaja çox oxşayır")
    elif v == "suspicious":
        st.warning("### ⚠️ ŞÜBHƏLİ — ehtiyatlı olun")
    else:
        st.success("### ✅ TƏHLÜKƏSİZ görünür")
    st.metric("Fırıldaq ehtimalı (ML modeli)", f"{prob * 100:.1f}%")
    st.progress(min(max(prob, 0.0), 1.0))
    bad = [r for w, r in reasons if w > 0]
    good = [r for w, r in reasons if w < 0]
    if bad:
        st.subheader("Şübhəli əlamətlər")
        for r in bad:
            st.markdown(f"- 🔴 {r}")
    for r in good:
        st.markdown(f"- 🟢 {r}")
    words = top_words(model, text)
    if words:
        st.subheader("Modelin diqqət etdiyi sözlər")
        st.write(", ".join(f"`{w}`" for w, _ in words))
    if v != "safe":
        st.info("**Məsləhət:** linkə keçməyin, kart məlumatlarını, PIN və SMS kodunu heç kimə verməyin. "
                "Şübhə varsa, bankın və ya qurumun rəsmi nömrəsinə özünüz zəng edin.")
    st.caption("Bu alət tədqiqat məqsədlidir və 100% dəqiq deyil. Son qərarı ehtiyatla verin.")


st.markdown("<style>.stMarkdown p, .stMarkdown li, textarea {font-size: 18px !important;}</style>",
            unsafe_allow_html=True)
st.title("🛡️ FişinqSkan")
st.markdown("**Azərbaycan dilində fırıldaqçı SMS-lərin maşın öyrənməsi ilə aşkarlanması**")

tab1, tab2, tab3 = st.tabs(["SMS-i yoxla", "Model necə işləyir", "Məlumat mənbələri"])

with tab1:
    st.markdown("#### 📷 1-ci yol: SMS-in ekran şəklini yükləyin")
    st.caption("Telefonda SMS-in şəklini çəkin (screenshot) və buraya yükləyin. Mətn avtomatik oxunacaq.")
    up = st.file_uploader("Ekran şəkli", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed")
    if up is not None and st.session_state.get("img_id") != up.file_id:
        st.session_state["img_id"] = up.file_id
        try:
            from PIL import Image
            from ocr import image_to_text
            with st.spinner("Şəkildəki mətn oxunur..."):
                st.session_state["sms"] = image_to_text(Image.open(up))
            st.session_state["auto_check"] = True
        except Exception as e:  # OCR quraşdırılmayıbsa və ya şəkil oxunmursa
            st.error(f"Şəkli oxumaq alınmadı. Mətni əl ilə yapışdırın. ({e})")
    if up is not None:
        with st.expander("Yüklənmiş şəkil", expanded=False):
            st.image(up, width=320)

    st.markdown("#### ✍️ 2-ci yol: SMS mətnini yapışdırın")
    cols = st.columns(len(EXAMPLES))
    for c, (name, txt) in zip(cols, EXAMPLES.items()):
        if c.button(name, width="stretch"):
            st.session_state["sms"] = txt
    text = st.text_area("SMS mətni (şəkildən oxunan mətni burada düzəldə bilərsiniz)", key="sms", height=180,
                        placeholder="Məsələn: Kartınız bloklanıb, təsdiq üçün linkə daxil olun...")

    clicked = st.button("🔍 Yoxla", type="primary", width="stretch")
    if clicked or st.session_state.pop("auto_check", False):
        if not text.strip():
            st.warning("Şəkildə və ya xanada mətn tapılmadı. Zəhmət olmasa SMS mətnini daxil edin.")
        else:
            show_result(text)

with tab2:
    st.markdown("""
**Metod.** Mətn TF-IDF üsulu ilə ədədlərə çevrilir (sözlər və 2–5 simvolluq hissələr). Sonra **Logistik Reqressiya**
modeli mesajın fırıldaq olma ehtimalını hesablayır. Əlavə olaraq qaydalara əsaslanan yoxlama mesajdakı linkləri,
təcililik sözlərini, kart/PIN/kod tələbini və hədiyyə vədlərini tapıb izah edir.

**Ekran şəkli:** yüklənən şəkildəki mətn Tesseract OCR proqramı ilə (Azərbaycan + ingilis dili) oxunur,
sonra eyni modelə verilir. Oxunan mətni yoxlamadan əvvəl düzəltmək olar.

**Qərar:** ehtimal ≥ 50% → *Fırıldaq*; ehtimal 30–50% və ya güclü şübhəli əlamətlər → *Şübhəli*; əks halda → *Təhlükəsiz*.
""")
    mpath = Path(__file__).parent / "metrics.json"
    if mpath.exists():
        m = json.loads(mpath.read_text(encoding="utf-8"))
        d = m["dataset"]
        st.markdown(f"**Məlumat dəsti:** UCI — {d['uci_ham']} normal + {d['uci_spam']} spam (ingilis dili); "
                    f"Azərbaycan dili — {d['az_safe']} təhlükəsiz + {d['az_fraud']} fırıldaq "
                    f"(onlardan {d['az_real']}-i real SMS, qalanı müəllif tərəfindən hazırlanmış nümunələrdir).")
        st.markdown("**Modellərin müqayisəsi (5 qatlı çarpaz yoxlama):**")
        rows = []
        for name, parts in m["cv_5fold"].items():
            for part, r in parts.items():
                rows.append({"Model": name, "Məlumat": part, "Dəqiqlik (accuracy)": r["accuracy"],
                             "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        a = m["ablation_uci_only_on_az"]
        st.markdown(f"**Eksperiment:** yalnız ingilis dilli UCI məlumatı ilə öyrədilmiş model Azərbaycan mesajlarında "
                    f"F1 = {a['f1']:.2f} göstərdi. Azərbaycan dilli nümunələr əlavə edildikdə F1 = "
                    f"{m['cv_5fold']['Logistic Regression']['Azərbaycan']['f1']:.2f} oldu. "
                    "Bu, ana dilində məlumatın vacibliyini göstərir.")

with tab3:
    st.markdown("""
- Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5CC84 (lisenziya: CC BY 4.0)
- Azərbaycan dilli nümunələr: real şübhəli SMS-lərin ekran şəkilləri (Bank Respublika, Azərpoçt adından saxta mesajlar)
  və onların əsasında layihə müəllifi tərəfindən hazırlanmış nümunələr (`data/az_sms.csv`).
- Shahbazov, V. (2026). SMS dataset for multi-class classification of ham, spam, and smishing in Azerbaijani language.
  *Problems of Information Technology* (jpit.az).
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
""")

st.divider()
st.caption("FişinqSkan · Sabahın alimləri 2026 · Müəllif: Səlim Saxrayev")
