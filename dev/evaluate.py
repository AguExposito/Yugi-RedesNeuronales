"""Evaluacion honesta en TEST (identidades no vistas) + curva Precision vs Umbral.

Cumple estrictamente con:
- ``U1/8 Evaluacion de los Modelos.ipynb``: estimar el error de generalizacion
  con datos independientes que la red NO vio durante el entrenamiento.
- ``U1/9 Seleccion de Modelos.ipynb``: el umbral ``tau*`` YA fue elegido en
  validacion por ``dev/build_gallery.py`` y aca se evalua CONGELADO sobre el
  conjunto de TEST intocado.
- ``FCC 02 Seccion 9``: Matriz de Confusion (TP, FP, TN, FN), Precision, Recall
  y F1-score de la decision binaria ``d_min <= tau*``.
- ``consigna_final.pdf`` (Anexo Identificacion con embeddings):
  * Top-1 y Top-5 sobre identidades no vistas.
  * Curva Precision / Recall / F1 vs umbral de distancia.
  * Rechazo de identidades fuera de la galeria y de imagenes no-carta.

Uso:
    python dev/evaluate.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from eval_data import build_split, eval_sets_available
from model import EmbeddingNet
from threshold import (
    binary_metrics,
    breakdown_rejection,
    l2_distances,
    sweep_thresholds,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
PRESENTACION_DIR = PROJECT_DIR / "presentacion"
TEST_SEED = 200


def load_model_and_gallery(device):
    checkpoint = torch.load(ARTIFACTS_DIR / "model.pt", map_location=device,
                            weights_only=False)
    model = EmbeddingNet(embedding_dim=checkpoint["embedding_dim"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    gallery = torch.load(ARTIFACTS_DIR / "gallery.pt", map_location="cpu",
                         weights_only=False)
    embeddings = gallery["embeddings"].float()
    names = list(gallery["names"])
    threshold = float(gallery["distance_threshold"])
    calib_info = gallery.get("threshold_calibration", {})
    return model, embeddings, names, threshold, calib_info


def evaluate_unseen_retrieval_and_threshold(base_emb, base_names, test_split, tau):
    """Evalua Top-1/Top-5 sobre cartas NO vistas y el umbral tau* congelado."""
    # Galeria de test = galeria base (804) + 60 identidades nuevas de test/in
    # dadas de alta solo por su embedding (sin reentrenar la red).
    test_gallery = torch.cat([base_emb, test_split["pos_ref"].float()], dim=0)
    test_names = base_names + list(test_split["pos_ref_names"])

    # 1. Consultas positivas: fotos simuladas de las cartas nuevas test/in
    dists_pos = l2_distances(test_split["pos_query"], test_gallery)
    d_min_pos, top1_idx = dists_pos.min(dim=1)
    top5_idx = dists_pos.topk(k=5, largest=False, dim=1).indices

    true_names = test_split["pos_query_names"]
    n_pos = len(true_names)
    top1_hits = 0
    top5_hits = 0
    openset_top1_hits = 0

    for i, t_name in enumerate(true_names):
        preds5 = [test_names[j] for j in top5_idx[i].tolist()]
        if preds5[0] == t_name:
            top1_hits += 1
            if float(d_min_pos[i].item()) <= tau:
                openset_top1_hits += 1
        if t_name in preds5:
            top5_hits += 1

    # 2. Consultas negativas: cartas Yu-Gi-Oh! fuera de galeria + no-cartas
    dists_neg = l2_distances(test_split["neg_query"], test_gallery)
    d_min_neg = dists_neg.min(dim=1).values

    bin_m = binary_metrics(d_min_pos, d_min_neg, tau)
    by_kind = breakdown_rejection(d_min_neg, test_split["neg_kind"], tau)
    curves = sweep_thresholds(d_min_pos, d_min_neg)

    retrieval = {
        "n_unseen_identities_added": len(test_split["pos_ref_names"]),
        "test_gallery_size": len(test_names),
        "n_positive_queries": n_pos,
        "top1_accuracy": round(top1_hits / n_pos, 4),
        "top5_accuracy": round(top5_hits / n_pos, 4),
        "openset_top1_accepted_and_correct": round(openset_top1_hits / n_pos, 4),
    }
    return retrieval, bin_m, by_kind, d_min_pos, d_min_neg, curves


def save_plots(d_pos, d_neg, neg_kind, curves, tau, bin_m):
    """Genera histograma de d_min + curva Precision/Recall/F1 vs umbral en Test."""
    d_cards_out = d_neg[[i for i, k in enumerate(neg_kind) if k.startswith("card_out")]].numpy()
    d_noncards = d_neg[[i for i, k in enumerate(neg_kind) if k == "noncard"]].numpy()
    d_pos_np = d_pos.numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # Panel 1: Distribuciones reales en TEST (sin data leakage)
    bins = torch.linspace(0.15, 1.25, 34).numpy()
    ax1.hist(d_pos_np, bins=bins, alpha=0.65, color="#16a34a",
             label=f"Positivos: Cartas en galería no vistas (n={len(d_pos_np)})")
    ax1.hist(d_cards_out, bins=bins, alpha=0.65, color="#f59e0b",
             label=f"Negativos: Cartas Yu-Gi-Oh! fuera de galería (n={len(d_cards_out)})")
    ax1.hist(d_noncards, bins=bins, alpha=0.65, color="#dc2626",
             label=f"Negativos: No-cartas / mesas / objetos (n={len(d_noncards)})")
    ax1.axvline(tau, color="#1e293b", linestyle="--", linewidth=2.2,
                label=f"Umbral calibrado en Val: τ* = {tau:.4f}")
    ax1.set_title("Distribución de d_mín en TEST (Datos fuera de entrenamiento)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Distancia Euclidiana mínima a la galería (d_mín)")
    ax1.set_ylabel("Cantidad de consultas")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Panel 2: Curva Precision, Recall y F1 vs Umbral (exigida por consigna_final.pdf)
    t_vals = curves["tau"].numpy()
    mask = (t_vals >= 0.25) & (t_vals <= 1.15)
    ax2.plot(t_vals[mask], curves["precision"].numpy()[mask] * 100.0,
             color="#2563eb", linewidth=2.0, label="Precisión (%)")
    ax2.plot(t_vals[mask], curves["recall"].numpy()[mask] * 100.0,
             color="#16a34a", linewidth=2.0, label="Recall / Aceptación genuinas (%)")
    ax2.plot(t_vals[mask], curves["f1"].numpy()[mask] * 100.0,
             color="#7c3aed", linewidth=2.3, label="F1-score (%)")
    ax2.axvline(tau, color="#1e293b", linestyle="--", linewidth=2.2,
                label=(f"τ* = {tau:.4f} (Test F1={100*bin_m['f1']:.1f}%, "
                       f"P={100*bin_m['precision']:.1f}%, R={100*bin_m['recall']:.1f}%)"))
    ax2.set_title("Precisión, Recall y F1 vs. Umbral de Distancia (TEST)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Umbral de distancia Euclidiana L2 (τ)")
    ax2.set_ylabel("Porcentaje (%)")
    ax2.set_ylim(0, 103)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5, loc="lower left")

    fig.tight_layout()
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    out_art = ARTIFACTS_DIR / "threshold_precision_recall_curve.png"
    fig.savefig(out_art)
    if PRESENTACION_DIR.exists():
        fig.savefig(PRESENTACION_DIR / "threshold_calibration.png")
    plt.close(fig)
    return out_art


def main():
    if not eval_sets_available():
        raise FileNotFoundError(
            "No se encontro data/eval_sets/eval_cards.json. "
            "Ejecutar primero: python dev/build_eval_sets.py"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluando en: {device}")

    model, base_emb, base_names, tau, calib_info = load_model_and_gallery(device)
    print(f"Galeria base: {len(base_names)} cartas | Umbral fijado en Validacion: tau* = {tau:.4f}")

    test_split = build_split(model, split="test", device=device, seed=TEST_SEED)
    retrieval, bin_m, by_kind, d_pos, d_neg, curves = evaluate_unseen_retrieval_and_threshold(
        base_emb, base_names, test_split, tau
    )

    print("\n=== 1. RETRIEVAL EN TEST (IDENTIDADES NUNCA VISTAS EN ENTRENAMIENTO) ===")
    print(f"  Galeria extendida de test : {retrieval['test_gallery_size']} cartas "
          f"(+{retrieval['n_unseen_identities_added']} nuevas sin reentrenar)")
    print(f"  Top-1 accuracy (cerrado)  : {100*retrieval['top1_accuracy']:.2f}% ({retrieval['n_positive_queries']} consultas)")
    print(f"  Top-5 accuracy (cerrado)  : {100*retrieval['top5_accuracy']:.2f}%")
    print(f"  Top-1 Open-Set (<= tau*)  : {100*retrieval['openset_top1_accepted_and_correct']:.2f}%")

    print(f"\n=== 2. DECISION BINARIA DEL UMBRAL EN TEST (tau* = {tau:.4f} CONGELADO) ===")
    print(f"  Matriz de confusion       : TP={bin_m['TP']} | FP={bin_m['FP']} | TN={bin_m['TN']} | FN={bin_m['FN']}")
    print(f"  Precision                 : {100*bin_m['precision']:.2f}%")
    print(f"  Recall (TPR)              : {100*bin_m['recall']:.2f}%")
    print(f"  F1-score                  : {100*bin_m['f1']:.2f}%")
    print(f"  Accuracy global           : {100*bin_m['accuracy']:.2f}%")
    print(f"  FAR (Falsos Positivos)    : {100*bin_m['fpr_far']:.2f}%")
    print(f"  FRR (Falsos Rechazos)     : {100*bin_m['fnr_frr']:.2f}%")

    print("\n=== 3. RECHAZO EN TEST DESGLOSADO POR TIPO DE NEGATIVO (d_min > tau*) ===")
    for kind, st in by_kind.items():
        print(f"  [{kind:15s}] Rechazadas: {100*st['rejection_rate']:5.1f}% "
              f"({st['rejected']}/{st['total']}) | d_min media={st['mean_d_min']:.4f} | min={st['min_d_min']:.4f}")

    plot_path = save_plots(d_pos, d_neg, test_split["neg_kind"], curves, tau, bin_m)
    report = {
        "threshold_tau": round(tau, 4),
        "validation_calibration": calib_info,
        "test_unseen_retrieval": retrieval,
        "test_threshold_binary_metrics": bin_m,
        "test_rejection_by_negative_type": by_kind,
    }
    out_json = ARTIFACTS_DIR / "threshold_evaluation_test.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nGrafico guardado en : {plot_path}")
    print(f"Reporte guardado en : {out_json}")


if __name__ == "__main__":
    main()
