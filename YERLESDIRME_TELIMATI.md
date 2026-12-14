# FişinqSkan saytını internetə çıxarmaq (təxminən 15 dəqiqə)

## 1. GitHub hesabı və repozitoriya
1. https://github.com saytına daxil olun (hesab yoxdursa "Sign up" ilə pulsuz açın).
2. Sağ yuxarıda **+** → **New repository**.
3. Repository name: `fisinqskan`. **Public** seçilsin. **Create repository** basın.
4. Açılan səhifədə **uploading an existing file** linkinə basın.
5. `fisinqskan.zip` faylını kompüterdə açın (sağ klik → Extract All). Açılan `fisinqskan` qovluğunun İÇİNDƏKİ bütün faylları və `data` qovluğunu seçib brauzerə sürükləyin.
6. Aşağıda **Commit changes** basın. Siyahıda `app.py`, `fisinq.py`, `requirements.txt`, `data` görünməlidir.

## 2. Streamlit Community Cloud
1. https://share.streamlit.io saytına daxil olun → **Continue with GitHub** (eyni GitHub hesabı ilə).
2. Sağ yuxarıda **Create app** → **Deploy a public app from GitHub**.
3. Repository: `sizin-adınız/fisinqskan`, Branch: `main`, Main file path: `app.py`.
4. App URL: `fisinqskan` yazın (tutulubsa, məsələn `fisinqskan-az`).
5. **Advanced settings** → Python version: **3.12** → Save.
6. **Deploy** basın. 2–4 dəqiqə gözləyin. Link belə olacaq: `https://fisinqskan.streamlit.app`

Bu linki müraciət formasının 10-cu bəndinə yazın.

## Qeyd
Sayt bir neçə gün istifadə olunmasa "yuxuya gedir". Onda "Yes, get this app back up!" düyməsini basmaq kifayətdir. Münsiflər baxmazdan əvvəl linki özünüz bir dəfə açın.
