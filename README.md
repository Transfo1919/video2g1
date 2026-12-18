# video2g1

Faire jouer au robot humanoïde **Unitree G1** un geste vu dans une vidéo.

On part d'une vidéo d'une personne (un lien YouTube ou un fichier). La pipeline extrait la pose 3D du corps, la transpose sur le squelette du G1, puis entraîne une politique qui rejoue le geste en simulation. Une application web enchaîne toutes les étapes sans taper de commande.

![Vidéo d'origine à gauche, G1 entraîné à droite](docs/medias/comparaison.gif)

*À gauche la vidéo d'origine, à droite le G1 qui rejoue le geste avec la politique entraînée (montage produit par l'étape C1). Le visage de la personne filmée est flouté.*

## Comment ça marche

![Schéma de la pipeline](docs/schemas/pipeline.png)

| Étape | Ce qu'elle fait | Outil (env conda) | Sortie |
|---|---|---|---|
| A1 Préparation | télécharge ou reprend la vidéo, la découpe, la passe à 30 images/s | yt-dlp, ffmpeg | `video.mp4` |
| A2 Pose 3D | retrouve la pose du corps image par image | PromptHMR (`phmr`) | `results.pkl` |
| A2.5 Adaptateur | met le résultat au format attendu par GMR et redresse le corps | `shim_prompthmr_to_gvhmr.py` (`phmr`) | `<geste>_gvhmr.pt` |
| A3 Retargeting | transpose le mouvement humain sur les articulations du G1 | GMR (`gvhmr`) | `<geste>_g1_motion.pkl` + vidéo |
| B1 Conversion | passe en CSV et corrige l'orientation (lacet) | `pkl_to_csv.py` (`unitree_rl_mjlab`) | `.csv` |
| B2 Référence | crée le mouvement de référence pour mjlab | `csv_to_npz` (`unitree_rl_mjlab`) | `.npz` + vidéo |
| B3 Entraînement | apprend une politique qui suit le mouvement | mjlab, tâche `Mjlab-Tracking-Flat-Unitree-G1` | `model_*.pt` |
| B4 Lecture | fait jouer la politique en simulation | `play_vue.py` | `motion.mp4` |
| C1 Montage | met la vidéo d'origine et le G1 côte à côte | `montage.py` (ffmpeg) | `montage_<geste>.mp4` (1920x1080) |

![Rendu de l'étape A3 et de l'étape B4](docs/medias/etapes_robot.jpg)

*À gauche, le geste transposé sur le G1 par GMR (A3), encore sans physique. À droite, la politique entraînée qui le rejoue dans le simulateur (B4) : le robot doit tenir debout tout seul.*

## L'application

![Capture de l'application](docs/medias/application.png)

*Une page : on colle un lien ou on choisit un fichier à gauche, on suit chaque étape à droite avec ses journaux et ses vidéos. Les aperçus vidéo sont floutés sur cette capture.*

![Architecture de l'application](docs/schemas/architecture.png)

- L'application Flask tourne sur le PC de calcul (port 5000).
- Une seule étape lourde utilise la carte graphique à la fois ; les autres attendent leur tour.
- Chaque job a son dossier `work/<job>` ; l'état des jobs est gardé dans `jobs.json`.
- TensorBoard (port 6006) affiche les courbes d'entraînement.

## Démarrage rapide

Sur le PC de calcul (Flask est dans le Python de miniconda) :

```bash
cd ~/g1_pipeline_app
~/miniconda3/bin/python app.py
```

Puis ouvrir `http://<ip-du-pc-de-calcul>:5000`, ou passer par un tunnel :

```bash
ssh -L 5000:localhost:5000 -L 6006:localhost:6006 <utilisateur>@<pc-de-calcul>
# puis http://localhost:5000
```

Ensuite : coller un lien, garder « Tout enchaîner automatiquement » coché, cliquer **Envoyer**. Un extrait de 10 à 30 s avec une seule personne bien visible donne les meilleurs résultats. L'entraînement B3 complet (30 000 itérations) prend plusieurs heures.

## Contenu du dépôt

| Dossier / fichier | Rôle |
|---|---|
| [video2G1.md](video2G1.md) | procédure complète à la main, étape par étape, et pièges connus |
| [app/](app/README.md) | application web qui enchaîne toute la pipeline |
| [correctifs/](correctifs/README.md) | correctifs à appliquer à PromptHMR après une installation neuve |
| [docs/schemas/](docs/schemas/) | schémas draw.io (fichiers `.drawio` modifiables et exports `.png`) |
| [docs/medias/](docs/medias/) | images et animation de ce README |

## Limites

- Le résultat reste en simulation : passer la politique sur le vrai G1 n'est pas couvert ici.
- L'application n'a pas d'authentification : à garder sur le réseau local ou derrière un tunnel.
- Une vidéo avec plusieurs personnes, une personne coupée par le cadre ou des mouvements très rapides donne une pose 3D peu fiable.
- N'utiliser que des vidéos qu'on a le droit d'exploiter.
