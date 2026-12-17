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



# ---------------------------------------------------------------- görünüş
st.markdown("""
<style>
.stMarkdown p, .stMarkdown li, textarea {font-size: 18px !important;}
.hero {background: linear-gradient(135deg, #0f2b5b 0%, #1f5fa8 60%, #3b8bd4 100%); color: white;
       padding: 28px 26px; border-radius: 18px; margin-bottom: 18px;}
.hero h1 {color: white; font-size: 2.3rem; margin: 0 0 6px 0; padding: 0;}
.hero p {color: #e6eefb; font-size: 1.1rem; margin: 0;}
.card {border: 1px solid #e3e8ef; border-radius: 14px; padding: 16px 18px; background: #fafcff; height: 100%;}
.card h4 {margin: 0 0 6px 0;}
.big {font-size: 2rem; font-weight: 700; color: #1f5fa8; margin: 0;}
.muted {color: #5b6675; font-size: 0.95rem;}
</style>
""", unsafe_allow_html=True)

METRICS = {}
_mp = Path(__file__).parent / "metrics.json"
if _mp.exists():
    METRICS = json.loads(_mp.read_text(encoding="utf-8"))


def f1(model, part="Azərbaycan"):
    return METRICS["cv_5fold"][model][part]["f1"]


def card(title, body):
    st.markdown(f'<div class="card"><h4>{title}</h4><div class="muted">{body}</div></div>', unsafe_allow_html=True)


st.markdown("""
<div class="hero">
<h1>🛡️ FişinqSkan</h1>
<p>Azərbaycan dilində fırıldaqçı SMS-lərin maşın öyrənməsi metodları ilə aşkarlanması</p>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["🏠 Ana səhifə", "🔍 SMS-i yoxla", "🔬 Tədqiqat", "📊 Nəticələr", "📚 Mənbələr", "👤 Müəllif"])

# ---------------------------------------------------------------- ana səhifə
with tabs[0]:
    st.markdown("### Problem")
    st.markdown(
        "Son illərdə Azərbaycanda bank, poçt və mobil operator adından göndərilən **saxta SMS-lər** çoxalıb. "
        "Bu mesajlar insanı saxta sayta keçməyə, kart məlumatlarını, PIN və ya SMS kodunu verməyə təşviq edir. "
        "Belə hücumlara **smişinq** (SMS + fişinq) deyilir. Xüsusilə yaşlı insanlar bu mesajları real mesajlardan "
        "ayırmaqda çətinlik çəkirlər.")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.image("assets/real_fake_sms.jpg", caption="Real saxta SMS-lər: Bank Respublika və Azərpoçt adından", width="stretch")
    with c2:
        st.image("assets/real_fake_azerpost.jpg", caption="Saxta 'gömrük rüsumu' SMS-i", width="stretch")
        st.markdown(
            "Bu mesajlarda ümumi əlamətlər var: **rəsmi quruma oxşayan saxta link** "
            "(bank-respublika.info, azerposttrack.cc), **təcililik** (\"24 saat ərzində\") və "
            "**məlumat və ya ödəniş tələbi**.")

    st.markdown("### Layihənin məqsədi")
    st.markdown(
        "Azərbaycan dilində yazılmış SMS-in fırıldaq olub-olmadığını **maşın öyrənməsi** ilə müəyyən edən və "
        "nəticəni **sadə dildə izah edən**, hər kəsin istifadə edə biləcəyi pulsuz veb-tətbiq yaratmaq.")

    st.markdown("### Necə işləyir?")
    a, b, c = st.columns(3)
    with a:
        card("1. SMS-i daxil edin", "Mətni yapışdırın və ya SMS-in ekran şəklini yükləyin. Şəkildəki mətn avtomatik oxunur (OCR).")
    with b:
        card("2. Model təhlil edir", "TF-IDF + Logistik Reqressiya modeli fırıldaq ehtimalını hesablayır, qaydalar isə şübhəli əlamətləri tapır.")
    with c:
        card("3. Nəticə və izah", "Fırıldaq / Şübhəli / Təhlükəsiz qərarı, ehtimal faizi və səbəblər göstərilir.")

    if METRICS:
        st.markdown("### Əsas nəticələr")
        d = METRICS["dataset"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Öyrədilən SMS sayı", f"{d['uci_ham'] + d['uci_spam'] + d['az_safe'] + d['az_fraud']:,}".replace(",", " "))
        m2.metric("F1 (Azərbaycan SMS-ləri)", f"{f1('Logistic Regression'):.2f}",
                  delta=f"+{f1('Logistic Regression') - METRICS['ablation_uci_only_on_az']['f1']:.2f} ana dili məlumatı ilə")
        m3.metric("F1 (ingilis SMS-ləri, UCI)", f"{f1('Logistic Regression', 'UCI (ingilis)'):.2f}")
        st.caption("F1 — modelin həm fırıldaqları tapma, həm də səhv həyəcan verməmə qabiliyyətini birlikdə ölçən göstəricidir (0–1). "
                   "Ətraflı: 📊 Nəticələr bölməsi.")

    st.info("👉 Öz SMS-inizi yoxlamaq üçün yuxarıdakı **🔍 SMS-i yoxla** bölməsinə keçin.")

# ---------------------------------------------------------------- yoxlama
with tabs[1]:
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

# ---------------------------------------------------------------- tədqiqat
with tabs[2]:
    st.markdown("### Tədqiqat sualı")
    st.markdown("Maşın öyrənməsi modeli Azərbaycan dilində yazılmış fırıldaqçı SMS-ləri nə dərəcədə dəqiq aşkar edə bilər "
                "və bunun üçün ana dilində məlumat nə qədər vacibdir?")
    st.markdown("### Fərziyyə")
    st.success("Yalnız ingilis dilli SMS-lərlə öyrədilmiş model Azərbaycan dilindəki fırıldaq SMS-lərini zəif tanıyacaq. "
               "Azərbaycan dilli nümunələr əlavə edildikdə modelin dəqiqliyi (F1) nəzərəçarpacaq dərəcədə artacaq.")

    st.markdown("### Məlumat dəsti")
    if METRICS:
        d = METRICS["dataset"]
        st.dataframe(pd.DataFrame([
            {"Mənbə": "UCI SMS Spam Collection (ingilis dili)", "Normal": d["uci_ham"], "Spam / fırıldaq": d["uci_spam"]},
            {"Mənbə": "Azərbaycan dilli SMS-lər", "Normal": d["az_safe"], "Spam / fırıldaq": d["az_fraud"]},
        ]), hide_index=True, width="stretch")
        st.markdown(f"Azərbaycan dilli {d['az_safe'] + d['az_fraud']} SMS-dən **{d['az_real']}-i real** mesajdır "
                    "(ekran şəkillərindən köçürülüb). Qalanları real fırıldaq nümunələrinin quruluşuna əsasən hazırlanmış "
                    "**sintetik** nümunələrdir: saxta bank, poçt, operator, uduş, iş təklifi, \"nömrəm dəyişib\" mesajları, "
                    "eləcə də real bank kodları, ödəniş bildirişləri və şəxsi yazışmalar.")

    st.markdown("### Metodlar")
    st.markdown("""
1. **Mətnin hazırlanması:** kiçik hərflərə çevirmə, linklərin işarələnməsi, rəqəmlərin ümumiləşdirilməsi.
2. **Xüsusiyyətlər (TF-IDF):** söz və söz cütləri (1–2 qram) + 2–5 simvolluq hissələr. Simvol hissələri Azərbaycan dilinin
   şəkilçili quruluşu üçün vacibdir (məs. *kartınız*, *kartınızı*, *kartınızda*).
3. **Modellər:** Naive Bayes, Logistik Reqressiya və Xətti SVM müqayisə edildi.
4. **Qiymətləndirmə:** 5 qatlı stratifikasiyalı çarpaz yoxlama (hər qatda Azərbaycan nümunələri var). Göstəricilər:
   dəqiqlik (accuracy), precision, recall, F1.
5. **Eksperiment (ablyasiya):** eyni model yalnız ingilis dilli UCI məlumatı ilə öyrədilib Azərbaycan SMS-lərində yoxlandı.
6. **İzah:** qaydalara əsaslanan modul saxta domenləri, təcililik sözlərini, kart/PIN/kod tələbini və uduş vədlərini göstərir.
7. **Ekran şəkli:** Tesseract OCR (Azərbaycan + ingilis dili) ilə şəkildəki mətn oxunur.
""")
    st.markdown("**Qərar qaydası:** ehtimal ≥ 50% → *Fırıldaq*; ehtimal 30–50% və ya güclü şübhəli əlamətlər → *Şübhəli*; "
                "əks halda → *Təhlükəsiz*.")

    st.markdown("### Məhdudiyyətlər")
    st.warning("""
- Azərbaycan dilli real SMS sayı hələ azdır; nəticələrin böyük hissəsi sintetik nümunələrə əsaslanır, ona görə ilkin hesab edilməlidir.
- Real bank təhlükəsizlik bildirişləri (məs. "kartınız bloklandı") fırıldaq SMS-lərinə çox oxşayır və bəzən *Şübhəli* kimi qiymətləndirilir.
- Model göndərənin nömrəsini və linkin real təhlükəliliyini yoxlamır, yalnız mətnə baxır.
- Növbəti addım: real SMS-lərin könüllülərdən toplanması və Azərbaycan dilli açıq məlumat dəstləri ilə genişləndirmə.
""")

# ---------------------------------------------------------------- nəticələr
with tabs[3]:
    if not METRICS:
        st.info("Nəticələr faylı (metrics.json) tapılmadı.")
    else:
        import altair as alt
        st.markdown("### Fərziyyənin yoxlanması")
        abl = METRICS["ablation_uci_only_on_az"]["f1"]
        lr = f1("Logistic Regression")
        adf = pd.DataFrame({"Öyrədilmə məlumatı": ["Yalnız ingilis (UCI)", "İngilis + Azərbaycan"], "F1": [abl, lr]})
        st.altair_chart(
            alt.Chart(adf).mark_bar(cornerRadiusEnd=6, size=46).encode(
                x=alt.X("F1:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Öyrədilmə məlumatı:N", sort=None, title=None),
                color=alt.Color("Öyrədilmə məlumatı:N", legend=None, scale=alt.Scale(range=["#9aa7b8", "#1f5fa8"])),
                tooltip=["Öyrədilmə məlumatı", alt.Tooltip("F1:Q", format=".3f")],
            ).properties(height=170) +
            alt.Chart(adf).mark_text(align="left", dx=6, fontSize=15).encode(
                x="F1:Q", y=alt.Y("Öyrədilmə məlumatı:N", sort=None), text=alt.Text("F1:Q", format=".2f")),
            width="stretch")
        st.markdown(f"Azərbaycan SMS-lərində F1 **{abl:.2f}-dən {lr:.2f}-ə** yüksəldi. **Fərziyyə təsdiqləndi:** ana dilində "
                    "məlumat fırıldaq SMS-lərinin aşkarlanması üçün həlledicidir.")

        st.markdown("### Modellərin müqayisəsi (F1, 5 qatlı çarpaz yoxlama)")
        rows = []
        for name, parts in METRICS["cv_5fold"].items():
            for part in ["Azərbaycan", "UCI (ingilis)"]:
                rows.append({"Model": name, "Məlumat": part, "F1": parts[part]["f1"]})
        cdf = pd.DataFrame(rows)
        st.altair_chart(
            alt.Chart(cdf).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("Model:N", title=None), x=alt.X("F1:Q", scale=alt.Scale(domain=[0, 1])),
                yOffset="Məlumat:N",
                color=alt.Color("Məlumat:N", scale=alt.Scale(range=["#1f5fa8", "#f0a030"]), legend=alt.Legend(orient="bottom")),
                tooltip=["Model", "Məlumat", alt.Tooltip("F1:Q", format=".3f")],
            ).properties(height=260),
            width="stretch")

        full = []
        for name, parts in METRICS["cv_5fold"].items():
            for part, r in parts.items():
                full.append({"Model": name, "Məlumat": part, "Accuracy": r["accuracy"], "Precision": r["precision"],
                             "Recall": r["recall"], "F1": r["f1"]})
        with st.expander("Bütün göstəricilər cədvəli"):
            st.dataframe(pd.DataFrame(full), hide_index=True, width="stretch")
        st.markdown(f"Azərbaycan SMS-lərində ən yüksək F1 **Xətti SVM** ({f1('Linear SVM'):.2f}) göstərdi, Logistik Reqressiya "
                    f"({f1('Logistic Regression'):.2f}) ona yaxındır. Saytda Logistik Reqressiya istifadə olunur, çünki o, "
                    f"ehtimal faizi verir. Naive Bayes ({f1('Naive Bayes'):.2f}) çoxlu səhv həyəcan verdi.")

        r = METRICS["cv_5fold"]["Logistic Regression"]["Azərbaycan"]
        st.markdown("### Logistik Reqressiya: Azərbaycan SMS-lərində səhvlər matrisi")
        cm = pd.DataFrame({"Həqiqət": ["Fırıldaq", "Fırıldaq", "Təhlükəsiz", "Təhlükəsiz"],
                           "Model": ["Fırıldaq", "Təhlükəsiz", "Fırıldaq", "Təhlükəsiz"],
                           "Say": [r["tp"], r["fn"], r["fp"], r["tn"]]})
        base = alt.Chart(cm).encode(x=alt.X("Model:N", title="Modelin qərarı", axis=alt.Axis(labelAngle=0)), y=alt.Y("Həqiqət:N", title="Həqiqi sinif"))
        st.altair_chart(
            (base.mark_rect(cornerRadius=6).encode(color=alt.Color("Say:Q", scale=alt.Scale(scheme="blues"), legend=None)) +
             base.mark_text(fontSize=22, fontWeight="bold").encode(
                 text="Say:Q", color=alt.condition(alt.datum.Say > 20, alt.value("white"), alt.value("#0f2b5b")))
             ).properties(height=230), width="stretch")
        st.caption(f"{r['tp']} fırıldaq düzgün tapıldı, {r['fn']} buraxıldı; {r['fp']} normal SMS səhvən fırıldaq sayıldı.")

        st.markdown("### Real SMS-lər üzrə yoxlama")
        names = {"fraud": "🚨 Fırıldaq", "suspicious": "⚠️ Şübhəli", "safe": "✅ Təhlükəsiz"}
        st.dataframe(pd.DataFrame([{"SMS (başlanğıc)": x["text"][:70] + "…",
                                    "Həqiqət": "Fırıldaq" if x["label"] else "Real bildiriş",
                                    "Ehtimal": f"{x['prob'] * 100:.0f}%", "Saytın qərarı": names[x["verdict"]]}
                                   for x in METRICS["real_az_messages"]]), hide_index=True, width="stretch")
        st.caption("3 real fırıldaq SMS-in hamısı tanındı. 2 real bank/operator bildirişi 'Şübhəli' kimi qiymətləndirildi; "
                   "bu, real bildirişlərin fırıldaq mesajlarına nə qədər oxşadığını göstərir.")

# ---------------------------------------------------------------- mənbələr
with tabs[4]:
    st.markdown("""
1. Almeida, T. A., & Hidalgo, J. M. G. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository.
   https://doi.org/10.24432/C5CC84 (lisenziya: CC BY 4.0)
2. Shahbazov, V. (2026). SMS dataset for multi-class classification of ham, spam, and smishing in Azerbaijani language.
   *Problems of Information Technology* (jpit.az).
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. Smith, R. (2007). An Overview of the Tesseract OCR Engine. *ICDAR 2007*, 629–633.
5. Azərbaycan dilli nümunələr: real şübhəli SMS-lərin ekran şəkilləri və onların əsasında hazırlanmış nümunələr (`data/az_sms.csv`).
""")
    st.markdown("Mənbə kodu və məlumat dəsti: [GitHub](https://github.com/selimsaxrayev1-sys/fisinqskan)")

# ---------------------------------------------------------------- müəllif
with tabs[5]:
    st.markdown("""
### Səlim Saxrayev
10-cu sinif şagirdi

**Layihə:** FişinqSkan: Azərbaycan dilində fırıldaqçı SMS-lərin maşın öyrənməsi metodları ilə aşkarlanması
**Kateqoriya:** Kompüter elmləri
**Müsabiqə:** "Sabahın alimləri" 2026

Layihənin məqsədi ailəmizin və cəmiyyətin, xüsusilə yaşlı insanların, saxta SMS-lərdən qorunmasına kömək etməkdir.
""")

st.divider()
st.caption("FişinqSkan · Sabahın alimləri 2026 · Müəllif: Səlim Saxrayev · Bu alət tədqiqat məqsədlidir və 100% dəqiq deyil.")
