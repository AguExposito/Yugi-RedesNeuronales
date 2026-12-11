"""Benchmark sin sesgo de metricas de distancia sobre identidades NO vistas.

Corrige dos sesgos metodologicos de la version anterior:
1. Antes evaluaba sobre las mismas cartas vistas en el entrenamiento. Ahora
   calibra el umbral optimo tau* de cada metrica en VALIDACION (cartas fuera de
   train + no-cartas) y mide desempeno real en TEST (otras cartas no vistas).
2. Antes usaba el cociente relativo (d_imp - d_gen) / d_imp, que inflaba
   artificialmente a la distancia Coseno (1 - cos = d_L2^2 / 2) solo por ser
   cuadratica respecto a d_L2. Ahora usa metricas operativas invariantes a
   transformaciones monotonas: Top-1, Top-5 y F1 de deteccion/rechazo en Test.

Nota honesta de catedra: el backbone ResNet-18 fue entrenado con Triplet Loss
usando distancia Euclidiana L2 sobre embeddings L2-normalizados (U1/10 Normas).
Este benchmark compara el comportamiento en inferencia sobre ese espacio.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "dev"))

from dataset import CardImageDataset  # noqa: E402
from eval_data import eval_sets_available, load_cards, load_noncards  # noqa: E402
from model import EmbeddingNet  # noqa: E402
from threshold import binary_metrics, l2_distances, select_threshold  # noqa: E402
from transforms import inference_transform, train_transform  # noqa: E402

ARTIFACTS_DIR = PROJECT_DIR / "artifacts"


def load_model(device):
    checkpoint = torch.load(ARTIFACTS_DIR / "model.pt", map_location=device, weights_only=False)
    model = EmbeddingNet(embedding_dim=checkpoint["embedding_dim"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def extract_raw_and_l2(model, tensors: list[torch.Tensor], device, batch=32):
    raw_out = []
    for i in range(0, len(tensors), batch):
        x = torch.stack(tensors[i:i + batch]).to(device)
        raw_out.append(model.backbone(x).cpu().float())
    raw = torch.cat(raw_out, dim=0)
    return raw, F.normalize(raw, p=2, dim=-1)


def prepare_raw_l2_split(model, split: str, device, seed: int):
    import random
    cards_in = load_cards(split, "in")
    cards_out = load_cards(split, "out")
    noncards = load_noncards(split)

    ref_t = [inference_transform(Image.open(p).convert("RGB")) for p, _ in cards_in]
    ref_raw, ref_l2 = extract_raw_and_l2(model, ref_t, device)

    random.seed(seed)
    torch.manual_seed(seed)
    pils_in = [Image.open(p).convert("RGB") for p, _ in cards_in]
    pos_t, pos_names = [], []
    for _ in range(2):
        for im, (_, name) in zip(pils_in, cards_in):
            pos_t.append(train_transform(im))
            pos_names.append(name)
    pos_raw, pos_l2 = extract_raw_and_l2(model, pos_t, device)

    random.seed(seed + 1)
    torch.manual_seed(seed + 1)
    out_clean_t = [inference_transform(Image.open(p).convert("RGB")) for p, _ in cards_out]
    out_photo_t = [train_transform(Image.open(p).convert("RGB")) for p, _ in cards_out]
    nc_t = [inference_transform(Image.open(p).convert("RGB")) for p in noncards]
    neg_raw, neg_l2 = extract_raw_and_l2(model, out_clean_t + out_photo_t + nc_t, device)

    return {
        "ref_names": [n for _, n in cards_in],
        "pos_names": pos_names,
        "l2": (ref_l2, pos_l2, neg_l2),
        "raw": (ref_raw, pos_raw, neg_raw),
    }


def distance_matrix(queries: torch.Tensor, gallery: torch.Tensor, metric: str) -> torch.Tensor:
    if metric == "euclidean_l2":
        return l2_distances(queries, gallery)
    if metric == "cosine":
        # 1 - cos(theta) mediante producto interno matricial sobre vectores unitarios
        qn = F.normalize(queries.float(), p=2, dim=-1)
        gn = F.normalize(gallery.float(), p=2, dim=-1)
        return (1.0 - qn @ gn.T).clamp(min=0.0)
    if metric == "manhattan_l1":
        return torch.cdist(queries.float(), gallery.float(), p=1.0)
    if metric == "chebyshev_linf":
        return torch.cdist(queries.float(), gallery.float(), p=float("inf"))
    raise ValueError(f"Metrica desconocida: {metric}")


def run_benchmark():
    if not eval_sets_available():
        raise FileNotFoundError("Ejecutar primero: python dev/build_eval_sets.py")

    device = torch.device("cpu")
    print(f"--- Benchmark de Distancias en Identidades NO Vistas ({device}) ---", flush=True)
    model = load_model(device)

    ds_base = CardImageDataset(transform=inference_transform)
    base_names = [ds_base.id_to_name[p.stem] for p in ds_base.files]
    loader = DataLoader(ds_base, batch_size=64, shuffle=False, num_workers=0)
    raw_list = []
    with torch.no_grad():
        for imgs, _, _ in loader:
            raw_list.append(model.backbone(imgs.to(device)).cpu().float())
    base_raw = torch.cat(raw_list, dim=0)
    base_l2 = F.normalize(base_raw, p=2, dim=-1)

    val_data = prepare_raw_l2_split(model, "val", device, seed=100)
    test_data = prepare_raw_l2_split(model, "test", device, seed=200)

    configs = [
        ("Euclidiana (L2) + Norm L2", "euclidean_l2", "l2"),
        ("Coseno (1 - cos) + Norm L2", "cosine", "l2"),
        ("Manhattan (L1) + Norm L2", "manhattan_l1", "l2"),
        ("Chebyshev (L-inf) + Norm L2", "chebyshev_linf", "l2"),
        ("Euclidiana (L2) SIN Norm L2", "euclidean_l2", "raw"),
        ("Manhattan (L1) SIN Norm L2", "manhattan_l1", "raw"),
    ]

    results = []
    for label, m_code, space in configs:
        b_gal = base_l2 if space == "l2" else base_raw
        v_ref, v_pos, v_neg = val_data[space]
        t_ref, t_pos, t_neg = test_data[space]

        # 1. Calibrar umbral optimo tau* de esta metrica en VALIDACION
        v_gal = torch.cat([b_gal, v_ref], dim=0)
        v_d_pos = distance_matrix(v_pos, v_gal, m_code).min(dim=1).values
        v_d_neg = distance_matrix(v_neg, v_gal, m_code).min(dim=1).values
        tau_star, _, _ = select_threshold(v_d_pos, v_d_neg)

        # 2. Evaluar en TEST (identidades nunca vistas + umbral tau* congelado)
        t_gal = torch.cat([b_gal, t_ref], dim=0)
        t_names = base_names + val_data["ref_names"] * 0 + test_data["ref_names"]

        # Medir latencia promedio por consulta individual
        t0 = time.perf_counter()
        for i in range(len(t_pos)):
            _ = distance_matrix(t_pos[i:i + 1], t_gal, m_code)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / len(t_pos)

        d_mat_pos = distance_matrix(t_pos, t_gal, m_code)
        t_d_pos = d_mat_pos.min(dim=1).values
        top5 = d_mat_pos.topk(k=5, largest=False, dim=1).indices

        top1_hits = top5_hits = 0
        for i, true_n in enumerate(test_data["pos_names"]):
            preds = [t_names[j] for j in top5[i].tolist()]
            if preds[0] == true_n:
                top1_hits += 1
            if true_n in preds:
                top5_hits += 1

        t_d_neg = distance_matrix(t_neg, t_gal, m_code).min(dim=1).values
        bm = binary_metrics(t_d_pos, t_d_neg, tau_star)

        n_q = len(test_data["pos_names"])
        results.append({
            "Configuracion": label,
            "Top-1 Test (%)": round(100.0 * top1_hits / n_q, 2),
            "Top-5 Test (%)": round(100.0 * top5_hits / n_q, 2),
            "F1 Umbral Test (%)": round(100.0 * bm["f1"], 2),
            "Precision Umbral (%)": round(100.0 * bm["precision"], 2),
            "Recall Umbral (%)": round(100.0 * bm["recall"], 2),
            "Umbral Calibrado Val": round(tau_star, 4),
            "Latencia (ms/query)": round(avg_ms, 3),
        })

    print("\n" + "=" * 96)
    print("COMPARACION DE METRICAS DE DISTANCIA EN TEST (IDENTIDADES NO VISTAS)")
    print("=" * 96)
    for r in results:
        print(
            f"{r['Configuracion']:<30} | Top-1: {r['Top-1 Test (%)']:6.2f}% | "
            f"Top-5: {r['Top-5 Test (%)']:6.2f}% | F1 Umbral: {r['F1 Umbral Test (%)']:6.2f}% | "
            f"tau*={r['Umbral Calibrado Val']:<7.4f} | {r['Latencia (ms/query)']:5.3f} ms"
        )
    print("=" * 96)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = ARTIFACTS_DIR / "distance_benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Grafico comparativo limpio (sin ratio de separabilidad sesgado)
    labels = [r["Configuracion"] for r in results]
    top1_v = [r["Top-1 Test (%)"] for r in results]
    f1_v = [r["F1 Umbral Test (%)"] for r in results]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=150)
    w = 0.36
    ax.bar([i - w / 2 for i in x], top1_v, width=w, color="#2563eb", label="Top-1 Retrieval Test (%)")
    ax.bar([i + w / 2 for i in x], f1_v, width=w, color="#16a34a", label="F1 Detección Umbral Test (%)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax.set_ylim(60, 104)
    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("Comparación de Métricas de Distancia en Test (Identidades Nunca Vistas)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "distance_metric_comparison.png")
    plt.close(fig)
    print(f"Guardados {out_json} y distance_metric_comparison.png")


if __name__ == "__main__":
    run_benchmark()
