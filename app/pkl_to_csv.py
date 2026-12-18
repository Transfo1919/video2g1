#!/usr/bin/env python3
"""
Convertit un fichier .pkl retargeté (format PromptHMR+GMR : fps, root_pos, root_rot, dof_pos)
vers le format .csv attendu par mjlab (root_pos, root_rot en xyzw, dof_pos).

Usage:
    python pkl_to_csv.py --input mouvement.pkl --output mouvement.csv --yaw-correction-deg 0

Le fichier .pkl attendu doit contenir un dict avec les clés :
    - fps: float
    - root_pos: array (N, 3)
    - root_rot: array (N, 4), format xyzw
    - dof_pos: array (N, num_dof)
"""

import argparse
import pickle

import numpy as np


def quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Produit de deux quaternions en convention xyzw."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Fichier .pkl source")
    parser.add_argument("--output", required=True, help="Fichier .csv de sortie")
    parser.add_argument(
        "--yaw-correction-deg",
        type=float,
        default=0.0,
        help="Rotation de lacet (yaw) a appliquer a l'orientation racine, en degres.",
    )
    parser.add_argument(
        "--auto-orient",
        action="store_true",
        help="Tourne le robot pour que sa direction moyenne regarde vers +x (de face pour la camera a 180). "
             "--yaw-correction-deg s'ajoute ensuite comme ajustement.",
    )
    args = parser.parse_args()

    with open(args.input, "rb") as f:
        motion = pickle.load(f)

    root_pos = np.asarray(motion["root_pos"])
    root_rot = np.asarray(motion["root_rot"])  # xyzw
    dof_pos = np.asarray(motion["dof_pos"])
    n_frames = root_rot.shape[0]

    print(f"Mouvement charge : {n_frames} frames a {motion.get('fps', '?')} FPS")
    print(f"root_pos: {root_pos.shape}, root_rot: {root_rot.shape}, dof_pos: {dof_pos.shape}")

    correction = args.yaw_correction_deg
    if args.auto_orient:
        x, y, z, w = root_rot.T
        cap = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        cap_moyen = np.degrees(np.arctan2(np.sin(cap).mean(), np.cos(cap).mean()))
        concentration = np.hypot(np.sin(cap).mean(), np.cos(cap).mean())
        print(f"Orientation automatique : direction moyenne du robot {cap_moyen:.0f} degres "
              f"(regularite {concentration:.2f} ; 1 = toujours dans la meme direction)")
        if concentration < 0.5:
            print("  Attention : le danseur tourne beaucoup, la direction moyenne est peu fiable.")
        correction = -cap_moyen + args.yaw_correction_deg

    if correction != 0.0:
        args.yaw_correction_deg = correction
        theta = np.radians(args.yaw_correction_deg)
        extra_yaw_xyzw = np.array([0.0, 0.0, np.sin(theta / 2), np.cos(theta / 2)])
        corrected_rot = np.zeros_like(root_rot)
        for i in range(n_frames):
            corrected_rot[i] = quat_mul_xyzw(extra_yaw_xyzw, root_rot[i])
        root_rot = corrected_rot
        # Les déplacements tournent avec le robot (autour de sa position de départ),
        # sinon il avancerait de côté par rapport à là où il regarde.
        c, s_ = np.cos(theta), np.sin(theta)
        rot2d = np.array([[c, -s_], [s_, c]])
        origine = root_pos[0, :2].copy()
        root_pos = root_pos.copy()
        root_pos[:, :2] = (root_pos[:, :2] - origine) @ rot2d.T + origine
        sens = "vers sa gauche" if args.yaw_correction_deg > 0 else "vers sa droite"
        print(f"Correction de lacet appliquee : {args.yaw_correction_deg:.1f} degres ({sens}), deplacements compris")

    csv_data = np.concatenate([root_pos, root_rot, dof_pos], axis=1)
    np.savetxt(args.output, csv_data, delimiter=",")
    print(f"CSV sauvegarde : {args.output} (shape: {csv_data.shape})")


if __name__ == "__main__":
    main()
