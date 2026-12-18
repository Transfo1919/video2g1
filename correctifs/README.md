# Correctifs des outils externes

Changements faits à la main dans les outils clonés sur le PC de calcul. Sans eux, la pipeline ne tourne pas à l'identique après une réinstallation.

## PromptHMR (étape A2)

Fichier : [prompthmr.patch](prompthmr.patch), pour [PromptHMR](https://github.com/yufu-wang/PromptHMR) au commit `3b566b7`.

| Fichier modifié | Pourquoi |
|---|---|
| `pipeline/camera/__init__.py` | le module de calibration pour caméra en mouvement (DROID-SLAM) ne se charge pas sur ce PC. L'import est rendu facultatif : PromptHMR démarre quand même, et l'erreur n'apparaît que si on demande vraiment cette calibration. Nos vidéos sont filmées caméra fixe, on n'en a pas besoin. |
| `pipeline/spec/cam_calib.py` | `torch.load(..., weights_only=False)` : les versions récentes de PyTorch refusent sinon de charger le modèle de calibration. |
| `pipeline/mcs_export_cam.py` | l'export glTF garde les couleurs et la forme du corps (pour la visualisation, pas indispensable à la pipeline). |

Pour l'appliquer sur une installation neuve :

```bash
cd ~/PromptHMR
git checkout 3b566b7
git apply /chemin/vers/video2g1/correctifs/prompthmr.patch
```

## GMR (étape A3)

Le dossier `~/GMR` du PC de calcul a perdu son lien git : on ne peut plus voir ce qui a été changé par rapport à l'original. À vérifier un jour, en le comparant à un clone neuf de GMR.
