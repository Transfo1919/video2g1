# App Pipeline G1

Interface web pour faire passer un geste d'une vidéo au G1 entraîné, sans taper les
commandes à la main : extraction de pose, retargeting, conversion, entraînement, lecture.

## Lancement

Flask est installé dans le Python de miniconda (pas dans le `python3` système) :

```bash
cd ~/g1_pipeline_app
~/miniconda3/bin/python app.py
```

Puis ouvrir, depuis une machine du même réseau : `http://<ip-du-serveur>:5000`
(ou via un tunnel : `ssh -L 5000:localhost:5000 ne@<serveur>`, puis `http://localhost:5000`).

L'adresse garde le job ouvert (`…:5000/#<id>`) : on peut partager le lien d'un job.

## Les étapes

| Étape | Outil (env conda) | Entrée → sortie |
|---|---|---|
| A1 Préparation vidéo | `prepare_video.py` (yt-dlp + ffmpeg, Python de l'app) | lien ou fichier → `~/PromptHMR/data/<geste>/<geste>.mp4` (30 images/s) |
| A2 Extraction de pose | PromptHMR (`phmr`) | `~/PromptHMR/data/<geste>/<geste>.mp4` → `~/PromptHMR/results/<geste>/results.pkl` |
| A2.5 Conversion | `shim_prompthmr_to_gvhmr.py` (`phmr`) | `results.pkl` → `results/<geste>/<geste>_gvhmr.pt` |
| A3 Retargeting G1 | GMR (`gvhmr`) | `.pt` → `~/GMR/results/<geste>_g1_motion.pkl` + vidéo `~/GMR/videos/` |
| B1 Conversion CSV | `pkl_to_csv.py` (`unitree_rl_mjlab`) | `.pkl` → `~/motions_local/<geste>.csv` |
| B2 Conversion NPZ | `mjlab.scripts.csv_to_npz` | `.csv` → `~/motions_local/<geste>.npz` + vidéo de référence |
| B3 Entraînement | `train Mjlab-Tracking-Flat-Unitree-G1` | `.npz` → `~/logs/rsl_rl/g1_tracking/<date>/model_*.pt` |
| B4 Lecture | `play …` (via `play_vue.py`) | checkpoint → `<run>/videos/play/*.mp4` |
| C1 Montage | `montage.py` (ffmpeg, Python de l'app) | vidéo A1 + vidéo B4 → `work/<job>/montage_<geste>.mp4` (1920x1080, côte à côte) |

Chaque étape vérifie que sa sortie a bien été produite avant de passer en « terminé ».

## Utilisation

1. **Envoyer une vidéo** : coller un lien (YouTube ou autre site pris en charge par yt-dlp)
   **ou** choisir un fichier. Début / fin facultatifs (`83`, `1:23` ou `0:01:23`) pour ne garder qu'un extrait.
   Le nom du geste est facultatif (tiré du lien ou du fichier ; `_2`, `_3`… ajouté s'il existe déjà,
   pour ne jamais réutiliser les résultats d'une autre vidéo).
   Pour une vidéo déjà sur le serveur, ne mettre que le nom du geste (dans Options).
2. **Tout enchaîner automatiquement** (coché par défaut) : les étapes s'enchaînent seules jusqu'à B4.
   Si la carte graphique est prise par un autre job, l'étape attend son tour. La chaîne s'arrête à la
   première étape en échec ; le bouton de l'en-tête la réactive et reprend là où elle s'est arrêtée.
   Sans enchaînement, cliquer **Lancer** sur chaque étape, dans l'ordre. **Arrêter** interrompt une étape
   (pour B3, comme un Ctrl+C : le dernier checkpoint est gardé et proposé en B4).
3. **Contrôle visuel** : un seul lecteur en haut du job, avec un onglet par vidéo produite : A1 (extrait préparé),
   A3 (retargeting), B2 (référence en simulation), B4 (politique entraînée), C1 (montage). Le bouton « ▶ vidéo »
   d'une étape l'ouvre dans ce lecteur. Les étapes terminées sont repliées ; cliquer sur leur titre les déplie.
4. **B1** : si le robot apparaît mal tourné, corriger le lacet (ex. `90` pour workout_kompa), puis refaire B1 à B4.
5. **B3** : 30 000 itérations par défaut (plusieurs heures). Pour un essai rapide : 1024 environnements, 100 itérations (~1 min).
6. **Ouvrir TensorBoard** (en haut à droite) : toutes les courbes d'apprentissage.

## Points de fonctionnement

- A1 convertit toujours à 30 images/s : GMR considère le mouvement à 30 images/s, une vidéo
  à 60 images/s donnerait sinon un geste deux fois trop lent. Avec un lien et une découpe,
  seul l'extrait est téléchargé. Modifier début/fin sous A1 puis **Relancer** refait la préparation
  (et, si l'enchaînement est activé, toute la suite).
- yt-dlp est installé dans `~/miniconda3` et utilise Node.js (`/usr/bin/node`) pour YouTube.
  Si YouTube change et que les téléchargements échouent : `~/miniconda3/bin/python -m pip install -U "yt-dlp[default]"`.

- A2.5 redresse le mouvement : PromptHMR estime la verticale d'après la caméra et se trompe
  parfois (vidéo filmée en plongée ou téléphone penché), le robot dansait alors penché de 20 à 30°.
  Le script mesure l'axe moyen du corps (chevilles vers tête) et remet le tout vertical ; le journal
  A2.5 affiche l'inclinaison corrigée. `--no-redressement` désactive la correction.
- La vidéo A3 filme le robot de face (`gmr_vue_face.py` règle la caméra de GMR sans modifier GMR ;
  `GMR_VUE_DECALAGE=90` pour un profil).
- Vidéos B2 et B4 filmées pareil (angle **Angle caméra**, 180° par défaut, et **Résolution**,
  1920x1080 par défaut, réglés sous B4 ; `npz_vue.py` et `play_vue.py` règlent la caméra sans modifier mjlab).
  B2 = mouvement de référence seul, B4 = robot entraîné seul ; cocher **Afficher le fantôme de référence**
  pour superposer la référence en vert. Après un changement d'angle ou de résolution, refaire B2 et B4.
- Orientation : le modèle du G1 est bien orienté (avant = x) ; c'est la direction du danseur par rapport
  à la caméra qui filme qui change d'une vidéo à l'autre. B1 « Orientation automatique » (cochée pour les
  nouveaux jobs) calcule la direction moyenne du robot sur toute la danse et le tourne pour qu'il soit de
  face (caméra à 180°) ; le champ « Ajustement » s'ajoute. La caméra de A3 se cale aussi sur la direction
  moyenne, pas sur la première image (souvent de biais).
- B1 : correction de lacet négative = le robot tourne vers sa droite, positive = vers sa gauche ;
  ses déplacements tournent avec lui. Pas besoin de réentraîner après une rotation : refaire B1, B2, B4.
- C1 met la vidéo d'origine et le robot entraîné côte à côte, synchronisés ; la durée est celle de la
  plus courte. Pour avoir toute la danse, régler « Longueur vidéo » de B4 à durée × 50 (ex. 1500 pour 30 s) ;
  le journal C1 donne la valeur. « Zoom sur le robot » (1,4 par défaut) ajuste sa taille à l'écran.
  Chaque vidéo de l'app a un lien « Télécharger la vidéo ».
- A2 réutilise `results.pkl` s'il existe déjà ; cocher **Recalculer** pour refaire
  l'extraction (l'ancien fichier est renommé, pas supprimé).
- A2 et B4 désactivent / referment les visualiseurs web interactifs (viser) des outils,
  qui sinon ne rendent jamais la main.
- B2 garde le NPZ en local (`WANDB_MODE=disabled`) : rien n'est envoyé sur wandb.
- `train`/`play` sont lancés depuis `~` : ils écrivent dans `~/logs/rsl_rl`.
- Un seul calcul lourd (B2/B3/B4) à la fois sur la carte graphique ; A2/A3 ne sont pas bloquées.
- Si l'app redémarre pendant une étape, celle-ci est signalée comme interrompue.
- **Retirer le job** l'enlève de la liste ; les fichiers produits restent sur le disque.

## Limites

- Pas d'authentification : à n'utiliser que sur un réseau de confiance (labo, VPN), jamais exposée sur Internet.
- Une seule personne est gardée en A2.5 : celle suivie le plus longtemps dans la vidéo.
- Vidéos en ligne : ne télécharger que des vidéos qu'on a le droit d'utiliser.
