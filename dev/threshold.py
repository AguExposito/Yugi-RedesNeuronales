"""Distancias en el espacio de embeddings y calibracion DINAMICA del umbral.

1) DISTANCIA (U1/10 "Normas": la distancia euclidiana es la norma L2 de la
   diferencia). Los embeddings salen L2-normalizados de EmbeddingNet
   (||e||_2 = 1), asi que viven en la hiperesfera unitaria S^127:
       d(u, v)^2 = ||u||^2 + ||v||^2 - 2 (u . v) = 2 (1 - cos(theta))
   => d en [0, 2]; d = 0 identicos (cos = 1), d = sqrt(2) ~ 1.4142 ortogonales /
      sin relacion (cos = 0), d = 2 opuestos (cos = -1).
   => similitud coseno exacta a partir de d:  cos(theta) = 1 - d^2 / 2.

   Estabilidad numerica: torch.cdist usa por defecto un atajo matricial
   (||a||^2 + ||b||^2 - 2ab) que pierde precision por cancelacion numerica cerca
   de d = 0. Usamos compute_mode="donot_use_mm_for_euclid_dist" para calcular la
   norma L2 directa y exacta (< 1 ms en CPU para ~1000 cartas).

2) UMBRAL tau (decision binaria de aceptacion / rechazo - Open-Set Detection):
   En produccion NO conocemos la etiqueta verdadera; solo observamos la
   distancia al vecino mas cercano en la galeria:
       d_min(x) = min_i d(f(x), e_i)
   - d_min <= tau  -> ACEPTAR ("es una carta conocida en la galeria", y = 1)
   - d_min >  tau  -> RECHAZAR ("no es carta o es carta fuera de galeria", y = 0)

   Como tau es un hiperparametro de decision, se calibra dinamicamente sobre un
   conjunto de VALIDACION con casos fuera del entrenamiento (U1/8 y U1/9),
   barriendo todos los cortes candidatos y eligiendo el que maximiza el F1-score
   de la decision binaria (Precision, Recall, F1 y Matriz de Confusion: FCC 02
   Seccion 9). Nunca se usa la etiqueta verdadera para medir Top-1 vs Top-2.
"""

import torch


def l2_distances(queries: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
    """Matriz de distancias euclidianas L2 exactas [Q, N]."""
    return torch.cdist(
        queries.float(),
        gallery.float(),
        p=2.0,
        compute_mode="donot_use_mm_for_euclid_dist",
    )


def min_distances(queries: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
    """Distancia L2 minima al vecino mas cercano de cada consulta [Q]."""
    return l2_distances(queries, gallery).min(dim=1).values


def cosine_from_l2(d: float | torch.Tensor):
    """Similitud coseno exacta para vectores L2-normalizados: cos = 1 - d^2 / 2."""
    return 1.0 - (d ** 2) / 2.0


def similarity_pct_from_l2(d: float) -> float:
    """Porcentaje de similitud geometrica [0..100%] consistente con cos(theta).

    - d = 0.0000 -> 100.0% (vectores identicos, theta = 0 grados)
    - d = 1.4142 ->   0.0% (vectores ortogonales / sin relacion, theta = 90 grados)
    Corrige la formula lineal anterior (1 - d/2), que asignaba ~29.3% a vectores
    ortogonales y >50% a imagenes de mesas vacias con d ~ 0.95.
    """
    cos_sim = float(cosine_from_l2(float(d)))
    return round(max(0.0, min(1.0, cos_sim)) * 100.0, 1)


def binary_metrics(d_pos: torch.Tensor, d_neg: torch.Tensor, tau: float) -> dict:
    """Matriz de confusion y metricas de la decision 'd_min <= tau => aceptar'."""
    tp = int((d_pos <= tau).sum())
    fn = int(d_pos.numel() - tp)
    fp = int((d_neg <= tau).sum())
    tn = int(d_neg.numel() - fp)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    total = tp + fp + tn + fn
    return {
        "tau": float(tau),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round((tp + tn) / total, 4) if total else 0.0,
        "fpr_far": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
        "fnr_frr": round(fn / (fn + tp), 4) if (fn + tp) else 0.0,
    }


def sweep_thresholds(d_pos: torch.Tensor, d_neg: torch.Tensor) -> dict:
    """Evalua dinamicamente todos los cortes candidatos entre distancias observadas."""
    scores = torch.unique(torch.cat([d_pos, d_neg]).float())
    mids = (scores[1:] + scores[:-1]) / 2.0
    taus = torch.cat([scores[:1] - 1e-4, mids, scores[-1:] + 1e-4])

    tp = (d_pos[None, :] <= taus[:, None]).sum(1).float()
    fp = (d_neg[None, :] <= taus[:, None]).sum(1).float()
    fn = float(d_pos.numel()) - tp
    tn = float(d_neg.numel()) - fp

    precision = torch.where(tp + fp > 0, tp / (tp + fp).clamp(min=1.0), torch.zeros_like(tp))
    recall = tp / (tp + fn).clamp(min=1.0)
    f1 = torch.where(
        precision + recall > 0,
        2.0 * precision * recall / (precision + recall).clamp(min=1e-12),
        torch.zeros_like(tp),
    )
    return {
        "tau": taus,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr_far": fp / (fp + tn).clamp(min=1.0),
        "fnr_frr": fn / (fn + tp).clamp(min=1.0),
    }


def select_threshold(d_pos: torch.Tensor, d_neg: torch.Tensor):
    """Elige dinamicamente tau* que maximiza el F1-score en validacion.

    Si varios cortes empatan en el F1 maximo (meseta), elige el centro de la
    meseta para maximizar el margen hacia ambos lados.
    """
    sw = sweep_thresholds(d_pos, d_neg)
    best_f1 = sw["f1"].max()
    tied = torch.nonzero(sw["f1"] >= best_f1 - 1e-9).flatten()
    idx = int(tied[len(tied) // 2])
    tau = float(sw["tau"][idx])
    return tau, binary_metrics(d_pos, d_neg, tau), sw


def breakdown_rejection(d_neg: torch.Tensor, neg_kind: list[str], tau: float) -> dict:
    """Tasa de rechazo (d_min > tau) desglosada por tipo de negativo."""
    out = {}
    for kind in sorted(set(neg_kind)):
        idxs = [i for i, k in enumerate(neg_kind) if k == kind]
        sub = d_neg[idxs]
        rejected = int((sub > tau).sum())
        out[kind] = {
            "total": len(idxs),
            "rejected": rejected,
            "rejection_rate": round(rejected / len(idxs), 4) if idxs else 0.0,
            "mean_d_min": round(float(sub.mean()), 4) if idxs else 0.0,
            "min_d_min": round(float(sub.min()), 4) if idxs else 0.0,
        }
    return out


def calibrate_from_cache(gallery_emb: torch.Tensor, cache: dict):
    """Recalibra dinamicamente tau* para la galeria actual en milisegundos.

    Usa los embeddings de validacion (cartas fuera del entrenamiento + no-cartas):
    - Galeria de validacion = galeria activa + referencias de cartas val/in
      (embeddings nuevos no vistos en el entrenamiento).
    - Para cada consulta positiva y negativa mide UNICAMENTE d_min contra esa
      galeria (exactamente lo que ve inferencia en produccion).
    """
    calib_gallery = torch.cat([gallery_emb.detach().cpu().float(), cache["pos_ref"].float()], dim=0)
    d_pos = min_distances(cache["pos_query"], calib_gallery)
    d_neg = min_distances(cache["neg_query"], calib_gallery)
    tau, metrics, sw = select_threshold(d_pos, d_neg)
    kinds = cache.get("neg_kind", ["neg"] * len(d_neg))
    info = {
        "criterion": "max_f1_on_unseen_validation",
        "calibration_gallery_size": int(calib_gallery.shape[0]),
        "n_positives_unseen_in_gallery": int(d_pos.numel()),
        "n_negatives_total": int(d_neg.numel()),
        "rejection_by_negative_type": breakdown_rejection(d_neg, kinds, tau),
        "validation_metrics": metrics,
    }
    return tau, info, (d_pos, d_neg, sw)
