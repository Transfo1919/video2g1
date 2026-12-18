#!/usr/bin/env python3
"""
Lance « play » de mjlab (étape B4) en réglant l'angle de la caméra de la vidéo.

mjlab n'a pas d'option en ligne de commande pour l'azimut de la caméra (120 degrés
pour la tâche de suivi). Ce lanceur le modifie sans toucher à mjlab.
La caméra suit le torse du robot ; l'azimut est un angle dans le repère du monde.

Usage : python play_vue.py --azimut 180 [--sans-fantome] -- <arguments de play>
"""

import sys

import mjlab.scripts.play as play


def main():
    args = sys.argv[1:]
    azimut = 180.0
    fantome = True
    while args and args[0] != "--":
        if args[0] == "--azimut":
            azimut = float(args[1])
            args = args[2:]
        elif args[0] == "--sans-fantome":
            fantome = False
            args = args[1:]
        else:
            raise SystemExit(f"Option inconnue : {args[0]}")
    args = args[1:]

    load_origine = play.load_env_cfg

    def load_env_cfg(*a, **k):
        cfg = load_origine(*a, **k)
        cfg.viewer.azimuth = azimut
        # Le « fantôme » vert est le mouvement de référence dessiné par-dessus le robot.
        cfg.commands["motion"].debug_vis = fantome
        print(f"[vue] azimut caméra : {azimut:.0f} degrés, fantôme de référence : "
              f"{'affiché' if fantome else 'masqué'}", flush=True)
        return cfg

    play.load_env_cfg = load_env_cfg
    sys.argv = ["play"] + args
    play.main()


if __name__ == "__main__":
    main()
