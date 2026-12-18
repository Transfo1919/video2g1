#!/usr/bin/env python3
"""
Étape A2.5 : convertit la sortie de PromptHMR (results.pkl) vers le format GVHMR
attendu par GMR (scripts/gvhmr_to_robot.py).

PromptHMR écrit un dict joblib dont la clé "people" contient une entrée par personne
suivie (track). Pour chaque personne, "smplx_world" donne, image par image :
    pose  (N, 165)  axe-angle SMPL-X : [0:3] orientation globale, [3:66] 21 articulations du corps
    shape (N, 10)   coefficients de forme
    trans (N, 3)    translation dans le repère monde

GMR lit un fichier torch avec :
    {"smpl_params_global": {"body_pose" (N,63), "betas" (N,10), "global_orient" (N,3), "transl" (N,3)}}

Redressement : PromptHMR estime la verticale à partir de la caméra. Si cette estimation
est fausse (téléphone penché, plongée), tout le mouvement ressort incliné et le robot
danse penché. Le script mesure l'axe moyen du corps (chevilles vers tête) sur toute la
séquence et fait tourner le mouvement pour le remettre vertical (sans changer son cap),
puis recale les pieds sur le sol. --no-redressement le désactive.

Usage :
    python shim_prompthmr_to_gvhmr.py --results_pkl results/<geste>/results.pkl --output_pt <sortie>.pt
    (option --person <id> pour choisir une personne ; par défaut, celle suivie le plus longtemps)
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

SMPLX_DIR = Path("data/body_models/smplx")  # relatif à ~/PromptHMR (dossier de lancement)
HEAD, L_ANKLE, R_ANKLE, L_FOOT, R_FOOT = 15, 7, 8, 10, 11
SEUIL_DEG = 2.0       # en dessous, on ne touche à rien
ALERTE_DEG = 35.0     # au-dessus, la personne est peut-être couchée : on prévient


def _joints(body_model, orient, body_pose, betas, transl):
    n = len(orient)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    with torch.no_grad():
        out = body_model(global_orient=t(orient), body_pose=t(body_pose), betas=t(betas), transl=t(transl),
                         jaw_pose=torch.zeros(n, 3), leye_pose=torch.zeros(n, 3), reye_pose=torch.zeros(n, 3),
                         left_hand_pose=torch.zeros(n, 45), right_hand_pose=torch.zeros(n, 45),
                         expression=torch.zeros(n, 10))
    return out.joints[:, :22].numpy()


def redresser(pose, shape, trans):
    """Remet vertical l'axe moyen du corps (repère PromptHMR : y vers le haut)."""
    import smplx
    bm = smplx.create(str(SMPLX_DIR.parent), model_type="smplx", gender="neutral", ext="npz",
                      num_betas=10, use_pca=False, flat_hand_mean=True)
    orient, body = pose[:, :3], pose[:, 3:66]
    j = _joints(bm, orient, body, shape[:, :10], trans)
    axe = j[:, HEAD] - (j[:, L_ANKLE] + j[:, R_ANKLE]) / 2
    axe /= np.linalg.norm(axe, axis=1, keepdims=True)
    up = axe.mean(0); up /= np.linalg.norm(up)
    angle = np.degrees(np.arccos(np.clip(up[1], -1, 1)))
    print(f"Inclinaison moyenne du corps : {angle:.1f} degrés", flush=True)
    if angle < SEUIL_DEG:
        print("  verticale correcte, pas de redressement", flush=True)
        return trans
    if angle > ALERTE_DEG:
        print(f"  Attention : plus de {ALERTE_DEG:.0f} degrés, la personne est peut-être couchée ou"
              " la vidéo très penchée. Redressement appliqué quand même, vérifie la vidéo A3.", flush=True)
    axe_rot = np.cross(up, [0.0, 1.0, 0.0])
    corr = R.from_rotvec(axe_rot / np.linalg.norm(axe_rot) * np.radians(angle))
    # Rotation autour de l'origine du monde, en tenant compte du décalage du bassin SMPL-X
    # (la translation SMPL-X s'applique avant l'orientation globale, autour du bassin au repos).
    p0 = _joints(bm, np.zeros((1, 3)), np.zeros((1, 63)), shape[:1, :10], np.zeros((1, 3)))[0, 0]
    new_orient = (corr * R.from_rotvec(orient)).as_rotvec()
    new_trans = corr.apply(trans + p0) - p0
    pieds = lambda jj: jj[:, [L_ANKLE, R_ANKLE, L_FOOT, R_FOOT], 1].min(1)
    sol_avant = np.percentile(pieds(j), 10)
    j2 = _joints(bm, new_orient, body, shape[:, :10], new_trans)
    new_trans[:, 1] += sol_avant - np.percentile(pieds(j2), 10)
    pose[:, :3] = new_orient
    axe2 = j2[:, HEAD] - (j2[:, L_ANKLE] + j2[:, R_ANKLE]) / 2
    axe2 = (axe2 / np.linalg.norm(axe2, axis=1, keepdims=True)).mean(0)
    print(f"  redressé : inclinaison moyenne maintenant {np.degrees(np.arccos(axe2[1] / np.linalg.norm(axe2))):.1f} degrés",
          flush=True)
    return new_trans.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_pkl", required=True, help="results.pkl produit par PromptHMR (étape A2)")
    parser.add_argument("--output_pt", required=True, help="Fichier .pt au format GVHMR, lu par GMR (étape A3)")
    parser.add_argument("--person", default=None, help="Identifiant de la personne à garder (défaut : la plus longue)")
    parser.add_argument("--no-redressement", action="store_true", help="Ne pas remettre le mouvement vertical")
    args = parser.parse_args()

    data = joblib.load(args.results_pkl)
    people = data.get("people") or {}
    candidates = {k: p for k, p in people.items() if isinstance(p, dict) and p.get("smplx_world")}
    if not candidates:
        raise SystemExit(f"Aucune personne avec 'smplx_world' dans {args.results_pkl}")

    print("Personnes détectées :")
    for k, p in candidates.items():
        print(f"  id {k} : {len(p['smplx_world']['pose'])} images")

    if args.person is not None:
        key = next((k for k in candidates if str(k) == str(args.person)), None)
        if key is None:
            raise SystemExit(f"Personne {args.person} introuvable (disponibles : {list(candidates)})")
    else:
        key = max(candidates, key=lambda k: len(candidates[k]["smplx_world"]["pose"]))
    world = candidates[key]["smplx_world"]
    print(f"Personne retenue : id {key}")

    pose = np.asarray(world["pose"], dtype=np.float32)
    shape = np.asarray(world["shape"], dtype=np.float32)
    trans = np.asarray(world["trans"], dtype=np.float32)
    if pose.ndim != 2 or pose.shape[1] < 66:
        raise SystemExit(f"Format de pose inattendu : {pose.shape} (attendu (N, >=66))")
    if shape.ndim == 1:  # forme unique pour toute la séquence
        shape = np.repeat(shape[None], len(pose), axis=0)
    if not args.no_redressement:
        trans = redresser(pose, shape, trans)

    out = {
        "smpl_params_global": {
            "body_pose": torch.from_numpy(pose[:, 3:66].copy()),
            "betas": torch.from_numpy(shape[:, :10].copy()),
            "global_orient": torch.from_numpy(pose[:, :3].copy()),
            "transl": torch.from_numpy(trans.copy()),
        }
    }
    Path(args.output_pt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output_pt)
    print(f"Sauvegardé : {args.output_pt} ({len(pose)} images)")


if __name__ == "__main__":
    main()
