# Pipeline complète : Vidéo → Geste sur G1 (entraîné, simulé pour au final etre testé dans le réel)

Document unifié couvrant l'intégralité du processus, de la vidéo source jusqu'à une
politique RL entraînée qui reproduit le geste sur le G1 simulé, avec vidéo de contrôle
du résultat final.

**Deux parties, deux équipes d'outils distinctes :**
- **Partie A** — Vidéo → `.pkl` retargeté (PromptHMR + GMR). Validé les 3-4 août.
- **Partie B** — `.pkl` → politique RL entraînée (mjlab + mujoco-warp). Validé le 14 septembre.

Le point de jonction entre les deux parties est un seul fichier :
`robot_motion.pkl` (contient `fps`, `root_pos`, `root_rot` en **xyzw**, `dof_pos` sur 29 DOF).



---

# PARTIE A — Vidéo → geste retargeté (`.pkl`)

## Environnements conda (déjà installés)

| Env | Rôle | Python |
|---|---|---|
| `phmr` | Extraction de pose (PromptHMR) | 3.12 |
| `gmr` | Retargeting vers robot (GMR) | 3.10 |

## A.1 — Placer la vidéo source

```bash
mkdir -p ~/PromptHMR/data/nom_du_geste
cp /chemin/vers/video.mp4 ~/PromptHMR/data/nom_du_geste/original.mp4
```

## A.2 — Extraction de pose (env `phmr`)

```bash
conda activate phmr
cd ~/PromptHMR
python scripts/demo_video.py \
    --input_video ~/PromptHMR/data/nom_du_geste/original.mp4 \
    --static_camera --viser_subsample 4
```

**Sortie** : un `.pkl` (paramètres SMPL-X) sous `~/PromptHMR/results/<nom_dérivé_de_la_vidéo>/`
— le nom exact du dossier n'est pas garanti, chercher le fichier le plus récent :
```bash
find ~/PromptHMR/results -iname "*.pkl" -newer ~/PromptHMR/data/nom_du_geste/original.mp4
```

## A.3 — Retargeting vers le G1 (env `gmr`)

```bash
conda deactivate && conda activate gmr
cd ~/GMR
python scripts/smplx_to_robot.py \
    --smplx_file <chemin_vers_le_pkl_trouvé_en_A.2> \
    --robot unitree_g1 \
    --save_path ~/GMR/results/nom_du_geste_g1_motion.pkl \
    --rate_limit
```

**Sortie** : `nom_du_geste_g1_motion.pkl` — 29 DOF, format `root_pos`/`root_rot` (xyzw)/`dof_pos`,
directement compatible avec la Partie B.

Flag utile pour vérification visuelle sans fenêtre interactive (utile en headless) :
`--record_video --video_path apercu.mp4`

## Pièges Partie A

| # | Symptôme | Cause / Solution |
|---|---|---|
| A.1 | `AssertionError: ... does not exist` | La vidéo n'a pas été placée au bon chemin avant de lancer A.2 |
| A.2 | `CUDA error: no kernel image is available for execution on the device` pendant SAM2 | Ignorable — le script le signale lui-même comme non bloquant pour le résultat final |
| A.3 | Ça semble bloqué sur une barre `X/Y` qui ne bouge plus | Vérifier si c'est juste une sous-étape terminée (le pipeline enchaîne plusieurs barres tqdm successives) avant de conclure à un blocage réel |
| A.4 | Ancien memo mentionnant `scripts/extract_pose.py` / `video2robot` | Obsolète — ce wrapper n'existe plus sur ce serveur ; utiliser directement les scripts natifs `demo_video.py` (PromptHMR) et `smplx_to_robot.py` (GMR) ci-dessus |


---

# PARTIE B — `.pkl` → politique entraînée + vidéo (mjlab)

**Stack :** MuJoCo + `mujoco-warp` (GPU) + `mjlab` (framework RL) + `rsl_rl` (PPO).
**Pas de dépendance à Weights & Biases** — le Registry WandB nécessite un compte Équipe
payant (50$/mois/utilisateur), on l'évite entièrement.

## B.0 — Installation (une fois)

```bash
conda create -n unitree_rl_mjlab python=3.11 -y
conda activate unitree_rl_mjlab

sudo apt install -y libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev

# mjlab en DERNIÈRE version directement — pas via le wrapper unitree_rl_mjlab,
# dont les dépendances figées cassent avec les versions récentes de mujoco/mujoco-warp
pip install -U mjlab

python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pip show mjlab mujoco mujoco-warp | grep -E "Name|Version"   # doivent être cohérents entre eux
```

## B.1 — Conversion `.pkl` → `.csv`

Le format CSV attendu par mjlab : colonnes `[root_pos(3), root_rot_xyzw(4), dof_pos(29)]`,
sans en-tête, séparateur virgule — **exactement les champs présents dans `robot_motion.pkl`
généré en A.3**.

Script `pkl_to_csv.py` (fourni séparément) :
```bash
python pkl_to_csv.py --input robot_motion.pkl --output mon_geste.csv --yaw-correction-deg 0
```

⚠️ **Orientation** : selon le pipeline source, une rotation de lacet (yaw) constante peut
être nécessaire pour que le robot soit orienté correctement dans le référentiel monde de
mjlab. Pas de valeur universelle — recalibrer à chaque nouveau geste si besoin :
1. Convertir avec `--yaw-correction-deg 0`
2. Lancer B.2 avec `--render True`, regarder la vidéo générée
3. Ajuster l'angle/signe jusqu'à orientation correcte

*(Si le geste a déjà été validé visuellement en A.4 sur MuJoCo directement, cette étape de
calibration d'orientation est généralement déjà bonne — le monde MuJoCo est le même des
deux côtés. À vérifier au cas par cas.)*

## B.2 — Conversion `.csv` → `.npz` (local, sans WandB)

```bash
MUJOCO_GL=egl python -m mjlab.scripts.csv_to_npz \
    --input-file mon_geste.csv \
    --output-name mon_geste \
    --input-fps 30 \
    --output-fps 50 \
    --render True
```

Le script tente un upload WandB (échoue proprement si pas de Registry — ignorable).
**Le fichier local est dans `/tmp/motion.npz`** — copier immédiatement avant écrasement :

```bash
mkdir -p ~/motions_local
cp /tmp/motion.npz ~/motions_local/mon_geste.npz
```

Si `--render True`, une vidéo de contrôle est uploadée sur WandB dans un projet classique
(fonctionne sans compte Équipe). Vérifier cette vidéo avant de lancer un entraînement de
plusieurs heures.

## B.3 — Entraînement

```bash
MUJOCO_GL=egl train Mjlab-Tracking-Flat-Unitree-G1 \
    --env.commands.motion.motion-file ~/motions_local/mon_geste.npz \
    --env.scene.num-envs 4096 \
    --agent.logger tensorboard
```

- `--env.commands.motion.motion-file` (pas `--registry-name`) → 100% local
- `--agent.logger tensorboard` évite un bug `rsl_rl`/`wandb` (`start_method` non reconnu)
- `num-envs 4096` : bon compromis vitesse/mémoire sur RTX 5090 ; réduire si erreur mémoire GPU

**Suivi en direct** (second terminal) :
```bash
conda activate unitree_rl_mjlab
tensorboard --logdir ~/logs/rsl_rl --port 6006
```
Depuis la machine locale : `ssh -L 6006:localhost:6006 <user>@<serveur>`, puis `http://localhost:6006`

**Durée observée** : ~3h44 pour 30 000 itérations sur RTX 5090 (4096 environnements).

## B.4 — Évaluation et vidéo du résultat

Checkpoint final : `~/logs/rsl_rl/g1_tracking/<timestamp>/model_<dernière_itération>.pt`

```bash
cd ~
MUJOCO_GL=egl play Mjlab-Tracking-Flat-Unitree-G1 \
    --checkpoint-file ~/logs/rsl_rl/g1_tracking/<timestamp>/model_<N>.pt \
    --motion-file ~/motions_local/mon_geste.npz \
    --video True \
    --video-length <frames_a_50Hz>
```
(`--video-length` : ex. 1100 pour ~22s de mouvement)

Un viewer web (`viser`) démarre aussi automatiquement sur le port 8080 pour voir en direct :
```bash
ssh -L 8080:localhost:8080 <user>@<serveur>
```
puis `http://localhost:8080`.

La vidéo `.mp4` se trouve dans le même dossier que le checkpoint.

## Pièges Partie B

| # | Symptôme | Cause / Solution |
|---|---|---|
| B.1 | `AttributeError: mjtEnableBit has no attribute mjENBL_MULTICCD` | `mujoco`/`mujoco-warp` désynchronisés → réinstaller les deux à la même version |
| B.2 | `AttributeError: 'warp' has no attribute 'context'` | `warp-lang` incompatible avec ancienne API `mujoco-warp` → mettre à jour `mjlab` vers la dernière version plutôt que downgrader en cascade |
| B.3 | `ImportError: cannot import name 'update_assets'` | Survient uniquement si on utilise le wrapper `unitree_rl_mjlab` (déconseillé, API interne mjlab a changé) → utiliser `mjlab` directement, tâche `Mjlab-Tracking-Flat-Unitree-G1` |
| B.4 | `ValueError: project 'motions' not found` / `Unable to find organization for entity` | Tentative d'utiliser `--registry-name` (WandB Registry, compte Équipe payant requis) → utiliser `--env.commands.motion.motion-file` / `--motion-file` |
| B.5 | `pydantic_core.ValidationError: start_method` | Bug logger WandB par défaut de `rsl_rl` → `--agent.logger tensorboard` |
| B.6 | Robot couché / mal orienté en rejeu | Convention de quaternion ou axe "avant" différent → voir B.1, recalibrer `--yaw-correction-deg` |

---

# Résumé express bout-en-bout (copier-coller, tout déjà installé et sain)

```bash
# ===== PARTIE A : vidéo -> pkl =====
conda activate phmr
cd ~/PromptHMR
mkdir -p data/mon_geste && cp video.mp4 data/mon_geste/original.mp4
python scripts/demo_video.py --input_video data/mon_geste/original.mp4 --static_camera --viser_subsample 4

conda deactivate && conda activate gmr
cd ~/GMR
python scripts/smplx_to_robot.py \
    --smplx_file <pkl_trouvé_sous_~/PromptHMR/results/> \
    --robot unitree_g1 --save_path ~/GMR/results/mon_geste_g1_motion.pkl --rate_limit

# ===== PARTIE B : pkl -> politique entraînée + vidéo =====
conda deactivate && conda activate unitree_rl_mjlab
python pkl_to_csv.py --input ~/GMR/results/mon_geste_g1_motion.pkl \
    --output mon_geste.csv --yaw-correction-deg 0

MUJOCO_GL=egl python -m mjlab.scripts.csv_to_npz \
    --input-file mon_geste.csv --output-name mon_geste \
    --input-fps 30 --output-fps 50 --render True
cp /tmp/motion.npz ~/motions_local/mon_geste.npz

MUJOCO_GL=egl train Mjlab-Tracking-Flat-Unitree-G1 \
    --env.commands.motion.motion-file ~/motions_local/mon_geste.npz \
    --env.scene.num-envs 4096 --agent.logger tensorboard

MUJOCO_GL=egl play Mjlab-Tracking-Flat-Unitree-G1 \
    --checkpoint-file ~/logs/rsl_rl/g1_tracking/<timestamp>/model_<N>.pt \
    --motion-file ~/motions_local/mon_geste.npz \
    --video True --video-length 1100
```

---

# Après cette étape (hors scope de ce document)

Déploiement sur G1 réel via `play_motion.py` + `rt/arm_sdk` — voir `briefing-g1-claude-code.md`
pour l'état des lieux (mapping non calibré, compensation de taille à vérifier).
