"""
entrenamiento_deteccion.py - Módulo de detección basado en IA (Secciones IV-D y V-D).

1. Divide eventos_features.csv en entrenamiento/prueba (80/20 estratificado).
2. Compara con validación cruzada (5 particiones) cuatro clasificadores
   supervisados: Árbol de decisión, Random Forest, SVM (RBF) y MLP.
3. Evalúa un detector de anomalías no supervisado (Isolation Forest)
   entrenado sólo con tráfico normal.
4. Compara contra la línea base de reglas estáticas.
5. Mide la generalización ante variantes de ataque NO vistas
   (dejar-una-variante-fuera).
6. Serializa el clasificador principal (Random Forest) con joblib.

Métricas: exactitud, precisión, sensibilidad (recall), F1 y AUC-ROC,
priorizando la tasa de falsos negativos (FNR).
"""
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import (CLASES, CSV_FEATURES, DIR_DATA, DIR_FIGURAS, DIR_RESULTADOS, FEATURES,
                    MODELO_DETECCION, SEMILLA)
from reglas_baseline import clasificar_reglas

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
COLORES = {"normal": "#6b7280", "pppoe_spoof": "#2563eb", "pmkid": "#d97706"}


def modelos():
    return {
        "Árbol de decisión": DecisionTreeClassifier(max_depth=12, class_weight="balanced",
                                                    random_state=SEMILLA),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=SEMILLA),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True,
                                                         class_weight="balanced",
                                                         random_state=SEMILLA)),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32),
                                                             max_iter=400, early_stopping=True,
                                                             random_state=SEMILLA)),
    }


def metricas(y, pred, proba=None):
    m = {
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
    }
    ataque_real = y != "normal"
    m["fnr_ataques"] = float((pred[ataque_real] == "normal").mean())
    m["fpr_normal"] = float((pred[~ataque_real] != "normal").mean())
    if proba is not None:
        m["auc_roc_macro"] = roc_auc_score(label_binarize(y, classes=CLASES), proba,
                                           average="macro", multi_class="ovr")
    return {k: round(float(v), 4) for k, v in m.items()}


def main():
    df = pd.read_csv(CSV_FEATURES, parse_dates=["timestamp"])
    X, y = df[FEATURES], df["etiqueta"].values
    idx = np.arange(len(df))
    X_tr, X_te, y_tr, y_te, i_tr, i_te = train_test_split(
        X, y, idx, test_size=0.2, stratify=y, random_state=SEMILLA)
    pd.Series(i_te).to_csv(DIR_DATA / "indices_prueba.csv", index=False, header=["idx"])
    print(f"[deteccion] entrenamiento={len(X_tr)}  prueba={len(X_te)}")

    resultados, cv_res, probas = {}, {}, {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    for nombre, mdl in modelos().items():
        t0 = time.time()
        cv = cross_validate(mdl, X_tr, y_tr, cv=skf, scoring=["f1_macro", "recall_macro"], n_jobs=1)
        cv_res[nombre] = {"cv_f1_macro_media": round(cv["test_f1_macro"].mean(), 4),
                          "cv_f1_macro_std": round(cv["test_f1_macro"].std(), 4),
                          "cv_recall_macro_media": round(cv["test_recall_macro"].mean(), 4)}
        mdl.fit(X_tr, y_tr)
        t_ent = time.time() - t0
        t1 = time.time()
        proba = mdl.predict_proba(X_te)
        lat_ms = (time.time() - t1) / len(X_te) * 1000
        orden = [list(mdl.classes_).index(c) for c in CLASES]
        proba = proba[:, orden]
        pred = np.array(CLASES)[proba.argmax(1)]
        probas[nombre] = proba
        resultados[nombre] = {**metricas(y_te, pred, proba), **cv_res[nombre],
                              "t_entrenamiento_s": round(t_ent, 2),
                              "latencia_inferencia_ms": round(lat_ms, 4)}
        print(f"  {nombre:20s} F1={resultados[nombre]['f1_macro']:.4f} "
              f"AUC={resultados[nombre]['auc_roc_macro']:.4f} FNR={resultados[nombre]['fnr_ataques']:.4f}")
        if nombre == "Random Forest":
            rf, pred_rf, proba_rf = mdl, pred, proba

    # ---------------------------------------------- Isolation Forest (anomalías)
    iso = IsolationForest(n_estimators=200, contamination=0.03, random_state=SEMILLA)
    iso.fit(X_tr[y_tr == "normal"])
    an = iso.predict(X_te) == -1
    y_bin = y_te != "normal"
    resultados["Isolation Forest (anomalías, binario)"] = {
        "accuracy": round(float((an == y_bin).mean()), 4),
        "precision_macro": round(precision_score(y_bin, an), 4),
        "recall_macro": round(recall_score(y_bin, an), 4),
        "f1_macro": round(f1_score(y_bin, an), 4),
        "fnr_ataques": round(float((~an[y_bin]).mean()), 4),
        "fpr_normal": round(float(an[~y_bin].mean()), 4),
        "auc_roc_macro": round(roc_auc_score(y_bin, -iso.score_samples(X_te)), 4)}

    # ------------------- Detector híbrido: RF (supervisado) + IF (anomalías)
    # Si el RF dice "normal" pero el Isolation Forest marca anomalía, el evento
    # se eleva como "anomalia" (alerta sin bloqueo automático). Cubre variantes
    # que el modelo supervisado nunca vio durante el entrenamiento.
    pred_h = np.where((pred_rf == "normal") & an, "anomalia", pred_rf)
    det_h = pred_h != "normal"
    resultados["Híbrido RF + Isolation Forest (binario)"] = {
        "accuracy": round(float((det_h == y_bin).mean()), 4),
        "precision_macro": round(precision_score(y_bin, det_h), 4),
        "recall_macro": round(recall_score(y_bin, det_h), 4),
        "f1_macro": round(f1_score(y_bin, det_h), 4),
        "fnr_ataques": round(float((~det_h[y_bin]).mean()), 4),
        "fpr_normal": round(float(det_h[~y_bin].mean()), 4)}
    joblib.dump(iso, MODELO_DETECCION.with_name("modelo_anomalias.pkl"))

    # --------------------------------------------------------- Reglas estáticas
    pred_reglas = clasificar_reglas(X_te)
    resultados["Reglas estáticas (línea base)"] = metricas(y_te, pred_reglas)

    # ------------------------------------------- Recall por variante de ataque
    var_te = df.loc[i_te, "variante"].values
    por_variante = []
    for v in sorted(set(var_te) - {"legitimo"}):
        m = var_te == v
        por_variante.append({"variante": v, "clase": y_te[m][0], "n": int(m.sum()),
                             "recall_rf": round(float((pred_rf[m] == y_te[m]).mean()), 4),
                             "recall_reglas": round(float((pred_reglas[m] == y_te[m]).mean()), 4)})
    por_variante = pd.DataFrame(por_variante)

    # ---------------------------- Generalización: dejar-una-variante-fuera (LOVO)
    lovo = []
    for v in sorted(set(df.variante) - {"legitimo"}):
        ent = df[df.variante != v]
        prb = df[df.variante == v]
        m = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=SEMILLA).fit(ent[FEATURES], ent.etiqueta)
        p = m.predict(prb[FEATURES])
        a_if = iso.predict(prb[FEATURES]) == -1
        lovo.append({"variante_no_vista": v, "clase": prb.etiqueta.iloc[0], "n": len(prb),
                     "detectada_como_ataque": round(float((p != "normal").mean()), 4),
                     "clase_correcta": round(float((p == prb.etiqueta.values).mean()), 4),
                     "isolation_forest_detecta": round(float(a_if.mean()), 4),
                     "hibrido_detecta": round(float(((p != "normal") | a_if).mean()), 4),
                     "reglas_detectada": round(float((clasificar_reglas(prb[FEATURES]) != "normal").mean()), 4)})
    lovo = pd.DataFrame(lovo)

    # -------------------------------------------------- Guardado de artefactos
    joblib.dump(rf, MODELO_DETECCION)
    rep = classification_report(y_te, pred_rf, digits=4, output_dict=True)
    json.dump({"modelos": resultados, "reporte_rf": rep}, open(DIR_RESULTADOS / "metricas_deteccion.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    pd.DataFrame(resultados).T.to_csv(DIR_RESULTADOS / "comparacion_modelos.csv")
    por_variante.to_csv(DIR_RESULTADOS / "recall_por_variante.csv", index=False)
    lovo.to_csv(DIR_RESULTADOS / "generalizacion_variantes_no_vistas.csv", index=False)
    print(classification_report(y_te, pred_rf, digits=4))
    print(por_variante.to_string(index=False))
    print(lovo.to_string(index=False))

    # ---------------------------------------------------------------- Figuras
    # 1. Matriz de confusión RF vs reglas
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, p, t in ((axs[0], pred_rf, "Random Forest (IA)"), (axs[1], pred_reglas, "Reglas estáticas")):
        cm = confusion_matrix(y_te, p, labels=CLASES)
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] / cm[i].sum() > 0.5 else "#111")
        ax.set_xticks(range(3), CLASES); ax.set_yticks(range(3), CLASES)
        ax.set_xlabel("Predicción"); ax.set_ylabel("Real"); ax.set_title(t)
    fig.tight_layout(); fig.savefig(DIR_FIGURAS / "diag_matrices_confusion.png"); plt.close(fig)

    # 2. Comparación de modelos
    nombres = list(resultados.keys())
    met = ["f1_macro", "recall_macro", "fnr_ataques", "fpr_normal"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.2
    pal = ["#2563eb", "#16a34a", "#dc2626", "#d97706"]
    for k, (mm, c) in enumerate(zip(met, pal)):
        ax.bar(np.arange(len(nombres)) + (k - 1.5) * w, [resultados[n][mm] for n in nombres], w,
               label=mm, color=c)
    cortos = {"Isolation Forest (anomalías, binario)": "Isolation\nForest*",
              "Híbrido RF + Isolation Forest (binario)": "Híbrido\nRF+IF*",
              "Reglas estáticas (línea base)": "Reglas\nestáticas"}
    ax.set_xticks(range(len(nombres)), [cortos.get(n, n.replace(" (", "\n(")) for n in nombres], fontsize=7.5)
    ax.text(1, -0.2, "* métricas binarias (ataque / normal)", transform=ax.transAxes, ha="right", fontsize=7)
    ax.set_ylim(0, 1.05); ax.legend(ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
    ax.set_title("Comparación de detectores (conjunto de prueba)", pad=22)
    fig.tight_layout(); fig.savefig(DIR_FIGURAS / "diag_comparacion_modelos.png"); plt.close(fig)

    # 3. Curvas ROC del RF (one-vs-rest)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    yb = label_binarize(y_te, classes=CLASES)
    for k, c in enumerate(CLASES):
        fpr, tpr, _ = roc_curve(yb[:, k], proba_rf[:, k])
        ax.plot(fpr, tpr, color=COLORES[c], label=f"{c} (AUC={roc_auc_score(yb[:, k], proba_rf[:, k]):.4f})")
    ax.plot([0, 1], [0, 1], "--", color="#9ca3af", lw=0.8)
    ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title("Curvas ROC – Random Forest"); ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout(); fig.savefig(DIR_FIGURAS / "diag_roc_rf.png"); plt.close(fig)

    # 4. Importancia de características
    imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.barh(imp.index, imp.values, color="#2563eb")
    ax.set_title("Importancia de características (Random Forest)")
    fig.tight_layout(); fig.savefig(DIR_FIGURAS / "diag_importancia_features.png"); plt.close(fig)
    imp.sort_values(ascending=False).round(4).to_csv(DIR_RESULTADOS / "importancia_features.csv", header=["importancia"])

    # 5. Recall por variante
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(por_variante))
    ax.bar(x - 0.2, por_variante.recall_rf, 0.4, label="Random Forest", color="#2563eb")
    ax.bar(x + 0.2, por_variante.recall_reglas, 0.4, label="Reglas estáticas", color="#9ca3af")
    ax.set_xticks(x, [f"{c}\n{v}" for v, c in zip(por_variante.variante, por_variante.clase)], fontsize=7.5)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Sensibilidad (recall)"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("Sensibilidad por variante de ataque")
    fig.tight_layout(); fig.savefig(DIR_FIGURAS / "diag_recall_variantes.png"); plt.close(fig)
    print("[deteccion] modelo ->", MODELO_DETECCION)


if __name__ == "__main__":
    main()
