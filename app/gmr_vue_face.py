#!/usr/bin/env python3
"""
Lance GMR scripts/gvhmr_to_robot.py en filmant le robot de face (étape A3).

GMR ne règle pas l'azimut de la caméra : selon l'orientation de la vidéo source,
on voit souvent le robot de dos. Ce lanceur ne modifie pas GMR : il fixe l'azimut
une fois, au premier pas, face au robot (puis la caméra suit le robot sans tourner,
donc si le danseur se retourne, on le voit se retourner).

Usage (depuis ~/GMR) : python gmr_vue_face.py [arguments de gvhmr_to_robot.py]
Variable GMR_VUE_DECALAGE : décalage en degrés (0 = face, 90 = profil, 180 = dos).
"""

import math
import os
import runpy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.getcwd())
from general_motion_retargeting import robot_motion_viewer as rmv  # noqa: E402

from general_motion_retargeting.utils import smpl as gsmpl  # noqa: E402

DECALAGE = float(os.environ.get("GMR_VUE_DECALAGE", "0"))
_step_origine = rmv.RobotMotionViewer.step
_caps_humain = []   # cap du bassin du danseur, toutes les images (calculé avant le rendu)


def _cap_du_robot(quat_wxyz):
    """Lacet (degrés) de l'axe avant (x) du robot, à partir du quaternion w,x,y,z."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


_donnees_origine = gsmpl.get_gvhmr_data_offline_fast


def _donnees_et_caps(*a, **k):
    res = _donnees_origine(*a, **k)
    frames = res[0] if isinstance(res, tuple) else res
    try:
        for f in frames:
            _caps_humain.append(_cap_du_robot(np.asarray(f["pelvis"][1])))
    except Exception as e:  # format inattendu : on garde le cap de la première image
        print(f"[vue] cap du danseur illisible ({e}), caméra calée sur la première image", flush=True)
        _caps_humain.clear()
    return res


gsmpl.get_gvhmr_data_offline_fast = _donnees_et_caps


def _cap_moyen(caps):
    r = np.radians(caps)
    return math.degrees(math.atan2(np.sin(r).mean(), np.cos(r).mean()))


def _step_face(self, root_pos, root_rot, dof_pos, *args, **kwargs):
    if not hasattr(self, "_azimut_face"):
        # Caméra devant le robot, calée sur sa direction MOYENNE sur toute la danse (la première
        # image est souvent de biais). Le robot suit le bassin du danseur à un décalage fixe près :
        # on mesure ce décalage sur la première image.
        cap0 = _cap_du_robot(np.asarray(root_rot))
        cap = cap0
        if _caps_humain:
            cap = _cap_moyen(_caps_humain) + (cap0 - _caps_humain[0])
            print(f"[vue] cap du robot : {cap0:.0f} degrés au début, {cap:.0f} en moyenne", flush=True)
        self._azimut_face = cap + 180.0 + DECALAGE
        print(f"[vue] azimut caméra fixé à {self._azimut_face:.0f} degrés", flush=True)
    self.viewer.cam.azimuth = self._azimut_face
    return _step_origine(self, root_pos, root_rot, dof_pos, *args, **kwargs)


rmv.RobotMotionViewer.step = _step_face

script = Path(os.getcwd()) / "scripts" / "gvhmr_to_robot.py"
sys.argv = [str(script)] + sys.argv[1:]
runpy.run_path(str(script), run_name="__main__")
