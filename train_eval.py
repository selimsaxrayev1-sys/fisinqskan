"""Eksperiment: modellərin müqayisəsi və real metriklər. İşə salmaq: python train_eval.py"""
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from fisinq import load_data, build_model, sample_weights, explain, verdict

SEED = 42
df = load_data()
y = df["y"].values
w = sample_weights(df)
# qat: dil + sinif birlikdə, ki hər qatda Azərbaycan nümunələri olsun
strata = df["lang"] + "_" + df["y"].astype(str)

def metr(yt, yp):
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return dict(n=int(len(yt)), accuracy=round(accuracy_score(yt, yp), 4),
                precision=round(precision_score(yt, yp, zero_division=0), 4),
                recall=round(recall_score(yt, yp, zero_division=0), 4),
                f1=round(f1_score(yt, yp, zero_division=0), 4), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))

models = {
    "Naive Bayes": lambda: MultinomialNB(alpha=0.1),
    "Logistic Regression": lambda: LogisticRegression(C=10, class_weight="balanced", max_iter=3000),
    "Linear SVM": lambda: LinearSVC(C=1, class_weight="balanced"),
}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
results = {}
oof_lr = np.zeros(len(df))
for name, mk in models.items():
    pred = np.zeros(len(df), dtype=int)
    for tr, te in skf.split(df, strata):
        m = build_model(mk())
        m.fit(df["text"].iloc[tr], y[tr], clf__sample_weight=w[tr])
        pred[te] = m.predict(df["text"].iloc[te])
        if name == "Logistic Regression":
            oof_lr[te] = m.predict_proba(df["text"].iloc[te])[:, 1]
    results[name] = {
        "hamısı": metr(y, pred),
        "UCI (ingilis)": metr(y[df.lang == "en"], pred[df.lang == "en"]),
        "Azərbaycan": metr(y[df.lang == "az"], pred[df.lang == "az"]),
    }

# Ablyasiya: yalnız ingilis dilli UCI ilə öyrədilmiş model Azərbaycan mesajlarında
en, az = df[df.lang == "en"], df[df.lang == "az"]
m = build_model(); m.fit(en["text"], en["y"])
abl = metr(az["y"].values, m.predict(az["text"]))

# Hibrid qərar (ML + qaydalar) — LR-in qatdan kənar ehtimalları ilə
hyb = np.array([1 if verdict(p, explain(t)) != "safe" else 0 for p, t in zip(oof_lr, df["text"])])
hybrid = {"hamısı": metr(y, hyb), "UCI (ingilis)": metr(y[df.lang == "en"], hyb[df.lang == "en"]),
          "Azərbaycan": metr(y[df.lang == "az"], hyb[df.lang == "az"])}

real = df[df.source == "az_real"]
real_rows = [dict(text=t[:90], label=int(l), prob=round(float(oof_lr[i]), 3), verdict=verdict(oof_lr[i], explain(t)))
             for i, t, l in zip(real.index, real["text"], real["y"])]

out = dict(dataset=dict(uci_ham=int(((df.lang == "en") & (y == 0)).sum()), uci_spam=int(((df.lang == "en") & (y == 1)).sum()),
                        az_safe=int(((df.lang == "az") & (y == 0)).sum()), az_fraud=int(((df.lang == "az") & (y == 1)).sum()),
                        az_real=int((df.source == "az_real").sum())),
           cv_5fold=results, ablation_uci_only_on_az=abl, hybrid_lr_rules=hybrid, real_az_messages=real_rows)
json.dump(out, open("metrics.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1))
