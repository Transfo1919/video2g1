#!/usr/bin/env python3
"""
Lance csv_to_npz de mjlab (étape B2) en filmant le mouvement de référence avec la même
caméra que la vidéo finale (B4) : même angle, même cadrage, même résolution.

csv_to_npz filme sinon en 640x480 sous un autre angle. Ce lanceur ne modifie pas mjlab.

Usage : python npz_vue.py --azimut 180 --res 1920x1080 -- <arguments de csv_to_npz>
"""

import sys

import mjlab
import mjlab.scripts.csv_to_npz as csv_to_npz
import tyro
from mjlab.viewer.viewer_config import ViewerConfig


def main():
    args = sys.argv[1:]
    azimut, largeur, hauteur = 180.0, 1920, 1080
    while args and args[0] != "--":
        if args[0] == "--azimut":
            azimut = float(args[1])
        elif args[0] == "--res":
            largeur, hauteur = (int(v) for v in args[1].lower().split("x"))
        args = args[2:]
    args = args[1:]

    class VueConfig(ViewerConfig):
        # Mêmes réglages que la caméra de la tâche de suivi (B4), angle et taille au choix.
        def __init__(self, **kw):
            kw.update(height=hauteur, width=largeur, azimuth=azimut, elevation=-5.0, distance=2.8, fovy=55.0,
                      origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot", body_name="torso_link")
            super().__init__(**kw)

    csv_to_npz.ViewerConfig = VueConfig
    print(f"[vue] référence filmée à {azimut:.0f} degrés, {largeur}x{hauteur}", flush=True)
    sys.argv = ["csv_to_npz"] + args
    tyro.cli(csv_to_npz.main, config=mjlab.TYRO_FLAGS)


if __name__ == "__main__":
    main()
