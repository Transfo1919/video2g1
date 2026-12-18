"""
App pipeline G1 : orchestration vidéo -> geste retargeté -> politique entraînée.

Lancement (avec un Python qui a Flask, par ex. celui de miniconda) :
    ~/miniconda3/bin/python ~/g1_pipeline_app/app.py
Puis ouvrir http://<ip-du-serveur>:5000 depuis le même réseau.

Toute la config (chemins des envs conda, dossiers de travail) est en haut de ce fichier.
"""

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from flask import Flask, jsonify, render_template_string, request, send_file, abort

# ============================================================================
# CONFIGURATION : à adapter à ton installation
# ============================================================================

HOME = Path.home()
APP_DIR = Path(__file__).resolve().parent

CONDA_BASE = HOME / "miniconda3" / "envs"
PYTHON_PHMR = CONDA_BASE / "phmr" / "bin" / "python"
PYTHON_GMR = CONDA_BASE / "gvhmr" / "bin" / "python"  # l'env conda s'appelle "gvhmr", pas "gmr"
PYTHON_MJLAB = CONDA_BASE / "unitree_rl_mjlab" / "bin" / "python"
TRAIN_BIN = CONDA_BASE / "unitree_rl_mjlab" / "bin" / "train"
PLAY_BIN = CONDA_BASE / "unitree_rl_mjlab" / "bin" / "play"
TENSORBOARD_BIN = CONDA_BASE / "unitree_rl_mjlab" / "bin" / "tensorboard"

PROMPTHMR_DIR = HOME / "PromptHMR"
GMR_DIR = HOME / "GMR"
VIDEO2ROBOT_DIR = HOME / "video2robot"
PYTHON_APP = Path(sys.executable)  # Python de l'app (miniconda) : a yt-dlp pour l'étape A1
PREPARE_SCRIPT = APP_DIR / "prepare_video.py"
SHIM_SCRIPT = APP_DIR / "shim_prompthmr_to_gvhmr.py"
PKL_TO_CSV_SCRIPT = APP_DIR / "pkl_to_csv.py"
MOTIONS_LOCAL_DIR = HOME / "motions_local"
# train/play écrivent dans "logs/rsl_rl" RELATIF au dossier courant : on les lance depuis HOME.
TRAIN_CWD = HOME
LOGS_RSL_RL_DIR = TRAIN_CWD / "logs" / "rsl_rl"
TRACKING_TASK = "Mjlab-Tracking-Flat-Unitree-G1"

JOBS_STATE_FILE = APP_DIR / "jobs.json"
JOB_LOGS_DIR = APP_DIR / "job_logs"
WORK_DIR = APP_DIR / "work"  # un sous-dossier par job (sorties annexes, ex. vidéo de B2)

TENSORBOARD_PORT = 6006
DEFAULT_NUM_ENVS = 4096
DEFAULT_MAX_ITERATIONS = 30000
DEFAULT_VIDEO_LENGTH = 1100  # images à 50 Hz, ~22 s
DEFAULT_CAMERA_AZIMUTH = 180.0  # angle de la caméra de la vidéo finale (mjlab : 120 par défaut)
DEFAULT_VIDEO_RES = "1920x1080"
VIDEO_RES_CHOICES = ("1280x720", "1920x1080", "2560x1440")
GMR_FPS = 30  # gvhmr_to_robot.py rééchantillonne toujours à 30 images/s

# ============================================================================

for d in (MOTIONS_LOCAL_DIR, JOB_LOGS_DIR, WORK_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)

STEPS = [
    ("A1", "Préparation de la vidéo", "base"),
    ("A2", "Extraction de pose (PromptHMR)", "phmr"),
    ("A25", "Conversion -> format GVHMR (shim)", "phmr"),
    ("A3", "Retargeting G1 (GMR)", "gvhmr"),
    ("B1", "Conversion CSV", "mjlab"),
    ("B2", "Conversion NPZ", "mjlab"),
    ("B3", "Entraînement", "mjlab"),
    ("B4", "Lecture + vidéo", "mjlab"),
    ("C1", "Montage vidéo d'origine + robot", "base"),
]
STEP_IDS = [s[0] for s in STEPS]
GPU_STEPS = ("B2", "B3", "B4")
RUN_CWD = {"A2": PROMPTHMR_DIR, "A25": PROMPTHMR_DIR, "A3": GMR_DIR, "B3": TRAIN_CWD, "B4": TRAIN_CWD}


class StepError(Exception):
    """Une étape ne peut pas démarrer (entrée manquante, etc.). Message affiché tel quel."""


class GpuBusy(StepError):
    """La carte graphique est prise par un autre job : l'enchaînement automatique attend."""


# ----------------------------------------------------------------------------
# État des jobs (persisté en JSON) et verrou GPU global
# ----------------------------------------------------------------------------

_jobs_lock = threading.RLock()
_gpu_lock = threading.Lock()
_gpu_busy_job = None    # id du job qui détient la carte graphique (None = libre)
_active_steps = set()   # (job_id, step_id) suivis par CETTE instance de l'app


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, TypeError):
        return False


def _normalize(job):
    """Complète les anciens jobs (étapes ajoutées depuis) et repère les étapes orphelines."""
    for sid in STEP_IDS:
        job["steps"].setdefault(sid, {"status": "pending", "pid": None})
    for sid, st in job["steps"].items():
        if st.get("status") != "running" or (job["id"], sid) in _active_steps:
            continue
        if _pid_alive(st.get("pid")):
            st["message"] = "Lancée avant un redémarrage de l'app : elle tourne, mais sa fin ne sera pas vérifiée."
        else:
            st["status"] = "failed"
            st["pid"] = None
            st["message"] = "Interrompue ou finie pendant un redémarrage de l'app : vérifie les logs, relance si besoin."
    return job


def _kill_group(pid, proc=None, grace=20):
    """SIGINT au groupe (comme Ctrl+C), puis SIGKILL si rien ne s'arrête au bout de `grace` s."""
    try:
        os.killpg(pid, signal.SIGINT)
    except ProcessLookupError:
        return
    deadline = time.time() + grace
    while time.time() < deadline:
        if (proc.poll() is not None) if proc else not _pid_alive(pid):
            return
        time.sleep(0.5)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _orphan_gpu_job():
    """Étape lourde encore vivante mais lancée par une instance précédente de l'app."""
    for j in _load_jobs().values():
        for sid in GPU_STEPS:
            st = j["steps"].get(sid, {})
            if st.get("status") == "running" and (j["id"], sid) not in _active_steps and _pid_alive(st.get("pid")):
                return j["id"]
    return None


def _load_jobs():
    with _jobs_lock:
        jobs = json.loads(JOBS_STATE_FILE.read_text()) if JOBS_STATE_FILE.exists() else {}
        for j in jobs.values():
            _normalize(j)
        return jobs


def _save_jobs(jobs):
    with _jobs_lock:
        tmp = JOBS_STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(jobs, indent=2, ensure_ascii=False))
        tmp.replace(JOBS_STATE_FILE)


def _update_job(job_id, fn):
    """Lecture-modification-écriture atomique d'un job."""
    with _jobs_lock:
        jobs = _load_jobs()
        job = jobs.get(job_id)
        if job is None:
            return None
        fn(job)
        _save_jobs(jobs)
        return job


def _new_job(gesture_name, extra=None):
    job_id = uuid.uuid4().hex[:8]
    job = {
        "id": job_id,
        "gesture_name": gesture_name,
        "video_filename": f"{gesture_name}.mp4",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "steps": {sid: {"status": "pending", "pid": None} for sid in STEP_IDS},
        "yaw_correction_deg": 0,
        "checkpoint_path": None,
        "video_path": None,
        **(extra or {}),
    }
    with _jobs_lock:
        jobs = _load_jobs()
        jobs[job_id] = job
        _save_jobs(jobs)
    return job_id, job


def _job_log_path(job_id, step_id):
    return JOB_LOGS_DIR / f"{job_id}_{step_id}.log"


def _job_work_dir(job_id):
    d = WORK_DIR / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------
# Fichiers de chaque étape (chemins déterministes, dérivés du nom du geste)
# ----------------------------------------------------------------------------

def _video_path(g):
    # demo_video.py nomme son dossier de sortie results/<nom_du_fichier_video> (sans
    # l'extension) : la vidéo doit donc s'appeler <geste>.mp4.
    return PROMPTHMR_DIR / "data" / g / f"{g}.mp4"


def _a2_results(g):
    return PROMPTHMR_DIR / "results" / g / "results.pkl"


def _a25_output(g):
    return PROMPTHMR_DIR / "results" / g / f"{g}_gvhmr.pt"


def _a3_output(g):
    return GMR_DIR / "results" / f"{g}_g1_motion.pkl"


def _a3_video(g):
    # gvhmr_to_robot.py enregistre videos/<robot>_<nom du .pt sans extension>.mp4 (relatif à GMR)
    return GMR_DIR / "videos" / f"unitree_g1_{_a25_output(g).stem}.mp4"


def _b1_csv(g):
    return MOTIONS_LOCAL_DIR / f"{g}.csv"


def _b2_npz(g):
    return MOTIONS_LOCAL_DIR / f"{g}.npz"


def _ensure_video(g):
    """Retrouve la vidéo source sous le nom attendu ; adopte un original.mp4 existant si besoin."""
    target = _video_path(g)
    if target.exists():
        return target
    for cand in (target.parent / "original.mp4", VIDEO2ROBOT_DIR / "data" / g / "original.mp4"):
        if cand.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(cand)
            return target
    raise StepError(f"Vidéo introuvable : {target}. Ajoute-la à la création du job, ou dépose-la à cet endroit.")


def _require(path, what):
    if not path or not Path(path).exists():
        raise StepError(f"{what} introuvable : {path}. Lance d'abord l'étape précédente.")
    return Path(path)


# ----------------------------------------------------------------------------
# Construction des commandes par étape
# ----------------------------------------------------------------------------

def cmd_step_A1(job, log):
    g = job["gesture_name"]
    wd = _job_work_dir(job["id"])
    cmd = [str(PYTHON_APP), str(PREPARE_SCRIPT), "--output", str(_video_path(g)), "--workdir", str(wd)]
    if job.get("source_url"):
        cmd += ["--url", job["source_url"]]
    elif job.get("source_file"):
        cmd += ["--input", str(_require(job["source_file"], "Fichier envoyé"))]
    else:  # pas de nouvelle source : on normalise la vidéo déjà présente sur le serveur
        existing = _ensure_video(g)
        cmd += ["--input", str(existing.resolve())]
    for key, flag in (("trim_start", "--start"), ("trim_end", "--end")):
        if job.get(key) not in (None, ""):
            cmd += [flag, str(job[key])]
    return cmd


def cmd_step_A2(job, log):
    g = job["gesture_name"]
    video = _ensure_video(g)
    res = _a2_results(g)
    if res.exists():
        if job.get("force_recompute"):
            backup = res.with_name(f"results.pkl.avant_{datetime.now():%Y%m%d_%H%M%S}")
            res.rename(backup)
            log(f"[app] Ancien résultat mis de côté : {backup.name}")
        else:
            log("[app] results.pkl existe déjà pour ce geste : PromptHMR le réutilise sans recalculer.")
            log("[app] Coche « Recalculer » pour refaire l'extraction.")
    # --no-run-viser : sinon demo_video.py ouvre son visualiseur web et ne se termine jamais.
    return [str(PYTHON_PHMR), "scripts/demo_video.py", "--input-video", str(video),
            "--static-camera", "--no-run-viser"]


def cmd_step_A25(job, log):
    g = job["gesture_name"]
    results = _require(job.get("a2_output_pkl") or _a2_results(g), "Résultat PromptHMR (A2)")
    return [str(PYTHON_PHMR), str(SHIM_SCRIPT), "--results_pkl", str(results), "--output_pt", str(_a25_output(g))]


def cmd_step_A3(job, log):
    g = job["gesture_name"]
    pt = _require(job.get("a25_output_pt") or _a25_output(g), "Fichier GVHMR (A2.5)")
    # gvhmr_to_robot.py ouvre un rendu MuJoCo même sans écran : xvfb-run fournit un
    # affichage virtuel (rendu CPU, ~3 images/s : c'est lent mais normal).
    # gmr_vue_face.py lance gvhmr_to_robot.py avec la caméra placée face au robot.
    return ["xvfb-run", "-a", str(PYTHON_GMR), str(APP_DIR / "gmr_vue_face.py"),
            "--gvhmr_pred_file", str(pt), "--robot", "unitree_g1",
            "--save_path", str(_a3_output(g)), "--record_video"]


def cmd_step_B1(job, log):
    g = job["gesture_name"]
    pkl = _require(job.get("gmr_output_pkl") or _a3_output(g), "Mouvement retargeté (A3)")
    return [str(PYTHON_MJLAB), str(PKL_TO_CSV_SCRIPT), "--input", str(pkl), "--output", str(_b1_csv(g)),
            "--yaw-correction-deg", str(job.get("yaw_correction_deg", 0))]


def _video_res(job):
    res = job.get("video_res") or DEFAULT_VIDEO_RES
    return res if res in VIDEO_RES_CHOICES else DEFAULT_VIDEO_RES


def cmd_step_B2(job, log):
    g = job["gesture_name"]
    csv = _require(_b1_csv(g), "CSV (B1)")
    # npz_vue.py : la vidéo de référence est filmée comme la vidéo finale (angle, cadrage, résolution).
    return [str(PYTHON_MJLAB), str(APP_DIR / "npz_vue.py"),
            "--azimut", str(job.get("camera_azimuth", DEFAULT_CAMERA_AZIMUTH)), "--res", _video_res(job), "--",
            "--input-file", str(csv),
            "--output-name", g, "--input-fps", str(GMR_FPS), "--output-fps", "50", "--render", "True"]


def cmd_step_B3(job, log):
    npz = _require(job.get("npz_path") or _b2_npz(job["gesture_name"]), "Fichier NPZ (B2)")
    return [str(TRAIN_BIN), TRACKING_TASK,
            "--env.commands.motion.motion-file", str(npz),
            "--env.scene.num-envs", str(job.get("num_envs", DEFAULT_NUM_ENVS)),
            "--agent.max-iterations", str(job.get("max_iterations", DEFAULT_MAX_ITERATIONS)),
            "--agent.logger", "tensorboard"]


def cmd_step_B4(job, log):
    npz = _require(job.get("npz_path") or _b2_npz(job["gesture_name"]), "Fichier NPZ (B2)")
    ckpt = _require(job.get("checkpoint_path"), "Checkpoint")
    w, h = _video_res(job).split("x")
    # play_vue.py lance « play » de mjlab en réglant l'angle de la caméra (pas d'option en ligne de commande).
    return [str(PYTHON_MJLAB), str(APP_DIR / "play_vue.py"),
            "--azimut", str(job.get("camera_azimuth", DEFAULT_CAMERA_AZIMUTH)),
            *([] if job.get("ghost") else ["--sans-fantome"]), "--",
            TRACKING_TASK, "--checkpoint-file", str(ckpt), "--motion-file", str(npz),
            "--video", "True", "--video-length", str(job.get("video_length", DEFAULT_VIDEO_LENGTH)),
            "--video-width", w, "--video-height", h]


def _montage_path(job):
    return _job_work_dir(job["id"]) / f"montage_{job['gesture_name']}.mp4"


def cmd_step_C1(job, log):
    src = _require(job.get("a1_video"), "Vidéo d'origine (A1)")
    rob = _require(job.get("video_path"), "Vidéo du robot (B4)")
    return [str(PYTHON_APP), str(APP_DIR / "montage.py"), "--source", str(src), "--robot", str(rob),
            "--output", str(_montage_path(job)), "--zoom", str(job.get("montage_zoom", 1.4))]


STEP_BUILDERS = {"A1": cmd_step_A1, "A2": cmd_step_A2, "A25": cmd_step_A25, "A3": cmd_step_A3,
                 "B1": cmd_step_B1, "B2": cmd_step_B2, "B3": cmd_step_B3, "B4": cmd_step_B4,
                 "C1": cmd_step_C1}


# ----------------------------------------------------------------------------
# Vérification des sorties : (ok, message, champs à enregistrer dans le job)
# ----------------------------------------------------------------------------

def _fresh(path, since):
    return path is not None and Path(path).exists() and Path(path).stat().st_mtime >= since - 1


def _newest(paths):
    paths = [p for p in paths if p.exists()]
    return max(paths, key=lambda p: p.stat().st_mtime) if paths else None


def _ckpt_iter(p):
    m = re.search(r"model_(\d+)\.pt$", p.name)
    return int(m.group(1)) if m else -1


def finalize_step(step_id, job, returncode, since, log_text):
    g = job["gesture_name"]
    if step_id == "A1":
        vid = _video_path(g)
        if returncode == 0 and _fresh(vid, since):
            return True, None, {"a1_video": str(vid)}
        return False, None, {}
    if step_id == "A2":
        res = _a2_results(g)
        if returncode == 0 and res.exists():
            return True, None, {"a2_output_pkl": str(res)}
        if "No persons detected" in log_text:
            return False, "Aucune personne détectée dans la vidéo : choisis un extrait où le danseur est bien visible.", {}
        if "out of memory" in log_text.lower():
            return False, "Mémoire de la carte graphique saturée : essaie un extrait plus court.", {}
        return False, None, {}
    if step_id == "A25":
        out = _a25_output(g)
        if returncode == 0 and _fresh(out, since):
            return True, None, {"a25_output_pt": str(out)}
        return False, None, {}
    if step_id == "A3":
        out, vid = _a3_output(g), _a3_video(g)
        if returncode == 0 and _fresh(out, since):
            return True, None, {"gmr_output_pkl": str(out), "a3_video": str(vid) if vid.exists() else None}
        return False, None, {}
    if step_id == "B1":
        return (returncode == 0 and _fresh(_b1_csv(g), since)), None, {}
    if step_id == "B2":
        # csv_to_npz écrit toujours /tmp/motion.npz, puis tente un envoi sur wandb : si seul
        # l'envoi échoue, le fichier est bon quand même.
        tmp = Path("/tmp/motion.npz")
        if not _fresh(tmp, since):
            return False, "Pas de /tmp/motion.npz produit.", {}
        dest = _b2_npz(g)
        shutil.copyfile(tmp, dest)
        vid = _job_work_dir(job["id"]) / "motion.mp4"
        extra = {"npz_path": str(dest), "b2_video": str(vid) if _fresh(vid, since) else None}
        msg = None if returncode == 0 else "NPZ produit ; seul l'envoi wandb a échoué (sans conséquence)."
        return True, msg, extra
    if step_id == "B3":
        m = re.findall(r"Logging experiment in directory:\s*(\S+)", log_text)
        run_dir = Path(m[-1]) if m else None
        if run_dir is None:
            root = LOGS_RSL_RL_DIR / "g1_tracking"
            run_dir = _newest([d for d in root.glob("*") if d.is_dir() and d.stat().st_mtime >= since]) if root.exists() else None
        ckpts = sorted(run_dir.glob("model_*.pt"), key=_ckpt_iter) if run_dir else []
        if returncode == 0 and ckpts:
            return True, None, {"run_dir": str(run_dir), "checkpoint_path": str(ckpts[-1])}
        extra = {"run_dir": str(run_dir)} if run_dir else {}
        if ckpts:  # arrêté en cours de route : on garde le dernier checkpoint disponible
            extra["checkpoint_path"] = str(ckpts[-1])
        return False, None, extra
    if step_id == "B4":
        ckpt = Path(job["checkpoint_path"])
        vid = _newest([v for v in (ckpt.parent / "videos" / "play").glob("*.mp4") if v.stat().st_mtime >= since - 1])
        if returncode == 0 and vid:
            return True, None, {"video_path": str(vid)}
        return False, None if returncode else "Aucune vidéo produite.", {}
    if step_id == "C1":
        out = _montage_path(job)
        if returncode == 0 and _fresh(out, since):
            return True, None, {"montage_video": str(out)}
        return False, None, {}
    return returncode == 0, None, {}


# ----------------------------------------------------------------------------
# Exécution en arrière-plan
# ----------------------------------------------------------------------------

def _b4_watcher(job, since):
    """play enregistre la vidéo puis reste ouvert dans son visualiseur interactif (viser) :
    dès que la vidéo est complète (taille stable), on considère l'étape terminée."""
    play_dir = Path(job["checkpoint_path"]).parent / "videos" / "play"
    last = {}

    def done():
        vids = [v for v in play_dir.glob("*.mp4") if v.stat().st_mtime >= since - 1] if play_dir.exists() else []
        for v in vids:
            size = v.stat().st_size
            if size > 0 and last.get(v) == size and time.time() - v.stat().st_mtime > 2:
                return True
            last[v] = size
        return False
    return done


WATCHERS = {"B4": _b4_watcher}


def _run_step_background(job_id, step_id, cmd, cwd, since, watcher=None):
    global _gpu_busy_job
    log_path = _job_log_path(job_id, step_id)
    returncode = -1
    with open(log_path, "a") as logf:
        logf.write(f"$ {' '.join(shlex.quote(c) for c in cmd)}\n(dossier : {cwd})\n\n")
        logf.flush()
        try:
            env = {**os.environ, "MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1"}
            if step_id == "B2":
                env["WANDB_MODE"] = "disabled"  # le NPZ est gardé en local, pas besoin du registre wandb
            proc = subprocess.Popen(cmd, cwd=cwd, stdout=logf, stderr=subprocess.STDOUT, env=env,
                                    start_new_session=True)  # groupe de processus à part : arrêt propre

            def set_pid(j):
                j["steps"][step_id]["pid"] = proc.pid
            _update_job(job_id, set_pid)
            while True:
                try:
                    returncode = proc.wait(timeout=3)
                    break
                except subprocess.TimeoutExpired:
                    if watcher and watcher():
                        logf.write("\n[app] Vidéo enregistrée : fermeture du visualiseur.\n")
                        logf.flush()
                        _kill_group(proc.pid, proc)
                        returncode = 0
                        break
        except Exception as e:
            logf.write(f"\n[app] Erreur au lancement : {e}\n")

    log_text = log_path.read_text(errors="replace")

    def finish(j):
        st = j["steps"][step_id]
        stopped = st.get("stop_requested")
        try:
            ok, msg, extra = finalize_step(step_id, j, returncode, since, log_text)
        except Exception as e:  # une vérification qui plante ne doit pas bloquer l'étape en « en cours »
            ok, msg, extra = False, f"Erreur de vérification : {e}", {}
        j.update({k: v for k, v in extra.items()})
        st["status"] = "done" if ok and not stopped else ("stopped" if stopped else "failed")
        st["message"] = msg if msg else (None if ok else f"Code de sortie {returncode}, voir les logs.")
        if stopped:
            st["message"] = "Arrêtée à la demande." + (f" {msg}" if msg else "")
        st["pid"] = None
        st.pop("stop_requested", None)
        st["finished_at"] = datetime.now().isoformat(timespec="seconds")

    job = _update_job(job_id, finish)
    _active_steps.discard((job_id, step_id))
    with open(log_path, "a") as logf:
        st = job["steps"][step_id] if job else {}
        logf.write(f"\n[app] Étape {step_id} : {st.get('status')}" + (f" ({st['message']})" if st.get("message") else "") + "\n")

    with _gpu_lock:
        if _gpu_busy_job == job_id:
            _gpu_busy_job = None
    if job and job.get("auto_chain") and job["steps"][step_id]["status"] == "done":
        _chain_next(job_id, step_id)


def _chain_next(job_id, step_id):
    """Enchaînement automatique : lance l'étape suivante ; attend si la carte graphique est prise."""
    idx = STEP_IDS.index(step_id)
    if idx + 1 >= len(STEP_IDS):
        return
    nxt = STEP_IDS[idx + 1]

    def set_msg(msg, status=None):
        def f(j):
            j["steps"][nxt]["message"] = msg
            if status:
                j["steps"][nxt]["status"] = status
        _update_job(job_id, f)

    def attempt():
        waiting = False
        while True:
            job = _load_jobs().get(job_id)
            if not job or not job.get("auto_chain") or job["steps"][nxt]["status"] == "running":
                if job and waiting and not job.get("auto_chain"):
                    set_msg(None)
                return
            try:
                _launch(job_id, nxt)
                return
            except GpuBusy as e:
                if not waiting:
                    set_msg(f"En attente : {e}")
                    waiting = True
                time.sleep(20)
            except StepError as e:
                set_msg(str(e), "failed")
                return
    threading.Thread(target=attempt, daemon=True).start()


def _launch(job_id, step_id):
    global _gpu_busy_job
    job = _load_jobs().get(job_id)
    if job["steps"][step_id]["status"] == "running":
        raise StepError("Cette étape tourne déjà.")
    gpu = step_id in GPU_STEPS
    busy = _orphan_gpu_job() if gpu else None
    with _gpu_lock:
        busy = busy or (_gpu_busy_job if gpu else None)
        if busy is not None:
            raise GpuBusy(f"Carte graphique occupée par le job {busy}. Attends la fin avant de lancer une étape lourde.")
        if gpu:
            _gpu_busy_job = job_id
    try:
        log_path = _job_log_path(job_id, step_id)
        log_path.write_text("")

        def log(line):
            with log_path.open("a") as f:
                f.write(line + "\n")
        cmd = STEP_BUILDERS[step_id](job, log)
        cwd = str(_job_work_dir(job_id) if step_id in ("A1", "B2") else RUN_CWD.get(step_id, APP_DIR))
    except Exception:
        with _gpu_lock:
            if gpu and _gpu_busy_job == job_id:
                _gpu_busy_job = None
        raise

    def mark_running(j):
        j["steps"][step_id].update({"status": "running", "pid": None, "message": None,
                                    "started_at": datetime.now().isoformat(timespec="seconds")})
    _active_steps.add((job_id, step_id))
    _update_job(job_id, mark_running)
    since = time.time()
    watcher = WATCHERS[step_id](job, since) if step_id in WATCHERS else None
    threading.Thread(target=_run_step_background, args=(job_id, step_id, cmd, cwd, since, watcher), daemon=True).start()


# ----------------------------------------------------------------------------
# Progression (lue dans les dernières lignes du log)
# ----------------------------------------------------------------------------

def _estimate_progress(text):
    if not text:
        return None
    tail = "\n".join(text.strip().splitlines()[-40:])
    m = re.findall(r"Learning iteration (\d+)\s*/\s*(\d+)", tail)  # rsl_rl (B3)
    if not m:
        pct = re.findall(r"(\d{1,3})%\|", tail)  # barres tqdm
        if pct:
            return min(100, int(pct[-1]))
        m = re.findall(r"(?:iteration|frame|step)\D{0,10}(\d+)\s*/\s*(\d+)", tail, re.IGNORECASE)
    if m:
        num, den = map(int, m[-1])
        if den > 0:
            return min(100, round(num / den * 100))
    return None


def _public_job(job):
    job = json.loads(json.dumps(job))
    for sid, st in job["steps"].items():
        if st["status"] == "running":
            lp = _job_log_path(job["id"], sid)
            st["progress"] = _estimate_progress(lp.read_text(errors="replace")) if lp.exists() else None
        else:
            st["progress"] = 100 if st["status"] == "done" else None
    job["media"] = {sid: bool(_media_path(job, sid)) for sid in ("A1", "A3", "B2", "B4", "C1")}
    return job


def _media_path(job, step_id):
    p = {"A1": job.get("a1_video"), "A3": job.get("a3_video"), "B2": job.get("b2_video"), "B4": job.get("video_path"),
         "C1": job.get("montage_video")}.get(step_id)
    return p if p and Path(p).exists() else None


# ----------------------------------------------------------------------------
# Routes API
# ----------------------------------------------------------------------------

def _get_job_or_404(job_id):
    job = _load_jobs().get(job_id)
    if not job:
        abort(404)
    return job


@app.route("/api/jobs", methods=["GET"])
def api_list_jobs():
    jobs = sorted(_load_jobs().values(), key=lambda j: j["created_at"], reverse=True)
    return jsonify([_public_job(j) for j in jobs])


def _slug(text):
    return re.sub(r"_+", "_", re.sub(r"[^a-zA-Z0-9_-]", "_", text)).strip("_-")[:40]


def _default_name(url, filename):
    if filename:
        return _slug(Path(filename).stem) or "video"
    u = urlparse(url)
    vid = parse_qs(u.query).get("v", [None])[0] or u.path.rstrip("/").split("/")[-1]
    return _slug(f"yt_{vid}" if "youtu" in u.netloc else (vid or "video")) or "video"


def _name_taken(g):
    if any(j["gesture_name"] == g for j in _load_jobs().values()):
        return True
    return any(p.exists() for p in (PROMPTHMR_DIR / "data" / g, PROMPTHMR_DIR / "results" / g,
                                    _a3_output(g), _b2_npz(g)))


def _existing_server_video(g):
    return any(p.exists() for p in (_video_path(g), _video_path(g).parent / "original.mp4",
                                    VIDEO2ROBOT_DIR / "data" / g / "original.mp4"))


@app.route("/api/jobs", methods=["POST"])
def api_create_job():
    """Nouveau job à partir d'un lien, d'un fichier, ou d'une vidéo déjà sur le serveur.
    L'étape A1 (préparation de la vidéo) démarre aussitôt."""
    f = request.form
    url = f.get("video_url", "").strip()
    video_file = request.files.get("video")
    has_file = bool(video_file and video_file.filename)
    if url and has_file:
        return jsonify({"error": "Donne un lien OU un fichier, pas les deux."}), 400
    if url and urlparse(url).scheme not in ("http", "https"):
        return jsonify({"error": "Le lien doit commencer par http:// ou https://"}), 400

    name = _slug(f.get("gesture_name", "").strip())
    if url or has_file:
        base = name or _default_name(url, video_file.filename if has_file else None)
        # Une nouvelle vidéo ne doit jamais réutiliser les résultats d'un ancien geste du même nom.
        name, n = base, 2
        while _name_taken(name):
            name, n = f"{base}_{n}", n + 1
    else:
        if not name:
            return jsonify({"error": "Donne un lien YouTube ou un fichier vidéo."}), 400
        if not _existing_server_video(name):
            return jsonify({"error": f"Aucune vidéo pour « {name} » sur le serveur : donne un lien ou un fichier."}), 400

    extra = {"source_url": url or None, "auto_chain": f.get("auto_chain") == "1",
             "trim_start": f.get("trim_start", "").strip() or None, "trim_end": f.get("trim_end", "").strip() or None}
    for key in ("max_iterations", "num_envs"):
        if f.get(key, "").strip().isdigit() and int(f[key]) > 0:
            extra[key] = int(f[key])
    job_id, job = _new_job(name, extra)
    if has_file:
        ext = Path(video_file.filename).suffix.lower() or ".mp4"
        src = _job_work_dir(job_id) / f"envoi{ext}"
        video_file.save(str(src))
        job = _update_job(job_id, lambda j: j.update({"source_file": str(src), "source_name": video_file.filename}))
    try:
        _launch(job_id, "A1")
    except StepError as e:
        _update_job(job_id, lambda j: j["steps"]["A1"].update({"status": "failed", "message": str(e)}))
    return jsonify(_load_jobs()[job_id])


@app.route("/api/jobs/<job_id>/auto-chain", methods=["POST"])
def api_auto_chain(job_id):
    """Active/désactive l'enchaînement automatique. À l'activation, reprend après la dernière étape finie."""
    _get_job_or_404(job_id)
    on = bool((request.get_json(silent=True) or {}).get("on"))
    job = _update_job(job_id, lambda j: j.update({"auto_chain": on}))
    if on and not any(st["status"] == "running" for st in job["steps"].values()):
        done = [sid for sid in STEP_IDS if job["steps"][sid]["status"] == "done"]
        if not done:
            try:
                _launch(job_id, STEP_IDS[0])
            except StepError as e:
                return jsonify({"error": str(e)}), 409
        else:
            _chain_next(job_id, done[-1])
    return jsonify({"auto_chain": on})


@app.route("/api/jobs/<job_id>", methods=["DELETE"])
def api_delete_job(job_id):
    """Retire le job de la liste (les fichiers produits restent sur le disque)."""
    with _jobs_lock:
        jobs = _load_jobs()
        job = jobs.get(job_id)
        if not job:
            abort(404)
        if any(st["status"] == "running" for st in job["steps"].values()):
            return jsonify({"error": "Une étape tourne encore : arrête-la d'abord."}), 409
        del jobs[job_id]
        _save_jobs(jobs)
    return jsonify({"status": "deleted"})


@app.route("/api/jobs/<job_id>/run/<step_id>", methods=["POST"])
def api_run_step(job_id, step_id):
    _get_job_or_404(job_id)
    if step_id not in STEP_BUILDERS:
        return jsonify({"error": "Étape inconnue"}), 400
    body = request.get_json(silent=True) or {}

    def apply(j):
        for key, cast in (("yaw_correction_deg", float), ("num_envs", int), ("max_iterations", int),
                          ("video_length", int), ("checkpoint_path", str), ("force_recompute", bool),
                          ("camera_azimuth", float), ("video_res", str), ("ghost", bool),
                          ("montage_zoom", float)):
            if key in body and body[key] not in (None, ""):
                j[key] = cast(body[key])
        for key in ("trim_start", "trim_end"):  # vide = pas de découpe
            if key in body:
                j[key] = str(body[key]).strip() or None
    _update_job(job_id, apply)
    try:
        _launch(job_id, step_id)
    except StepError as e:
        return jsonify({"error": str(e)}), 409
    return jsonify({"status": "started"})


@app.route("/api/jobs/<job_id>/stop/<step_id>", methods=["POST"])
def api_stop_step(job_id, step_id):
    job = _get_job_or_404(job_id)
    st = job["steps"].get(step_id)
    if not st or st["status"] != "running" or not st.get("pid"):
        return jsonify({"error": "Rien à arrêter."}), 409
    _update_job(job_id, lambda j: j["steps"][step_id].update({"stop_requested": True}))
    # SIGINT comme Ctrl+C (train sauvegarde proprement), puis SIGKILL si besoin
    threading.Thread(target=_kill_group, args=(st["pid"],), daemon=True).start()
    return jsonify({"status": "stopping"})


@app.route("/api/jobs/<job_id>/log/<step_id>", methods=["GET"])
def api_job_log(job_id, step_id):
    if step_id not in STEP_BUILDERS:
        abort(404)
    _get_job_or_404(job_id)
    log_path = _job_log_path(job_id, step_id)
    if not log_path.exists():
        return jsonify({"log": ""})
    text = log_path.read_text(errors="replace")
    # tqdm réécrit sa ligne avec \r : on ne garde que le dernier état de chaque ligne
    lines = [ln.split("\r")[-1] for ln in text.splitlines()]
    return jsonify({"log": "\n".join(lines[-300:])})


@app.route("/api/jobs/<job_id>/media/<step_id>")
def api_media(job_id, step_id):
    job = _get_job_or_404(job_id)
    p = _media_path(job, step_id)
    if not p:
        abort(404)
    if request.args.get("download"):
        nom = f"{job['gesture_name']}_{step_id}_{Path(p).name}"
        return send_file(p, as_attachment=True, download_name=nom)
    return send_file(p, conditional=True)


@app.route("/api/video/<job_id>")  # ancienne route, gardée pour compatibilité
def api_video(job_id):
    return api_media(job_id, "B4")


@app.route("/api/gpu-status", methods=["GET"])
def api_gpu_status():
    return jsonify({"busy_job": _gpu_busy_job})


@app.route("/api/tensorboard/start", methods=["POST"])
def api_tensorboard_start():
    try:
        subprocess.run(["pgrep", "-f", f"tensorboard.*{TENSORBOARD_PORT}"], check=True, capture_output=True)
        return jsonify({"status": "already_running", "port": TENSORBOARD_PORT})
    except subprocess.CalledProcessError:
        pass
    subprocess.Popen([str(TENSORBOARD_BIN), "--logdir", str(LOGS_RSL_RL_DIR),
                      "--port", str(TENSORBOARD_PORT), "--host", "0.0.0.0"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    time.sleep(1)
    return jsonify({"status": "started", "port": TENSORBOARD_PORT})


@app.route("/api/checkpoints", methods=["GET"])
def api_checkpoints():
    """Checkpoints disponibles pour B4, du run le plus récent au plus ancien."""
    results = []
    root = LOGS_RSL_RL_DIR / "g1_tracking"
    if root.exists():
        for run_dir in sorted((d for d in root.glob("*") if d.is_dir()), reverse=True):
            for ckpt in sorted(run_dir.glob("model_*.pt"), key=_ckpt_iter, reverse=True):
                results.append(str(ckpt))
    return jsonify(results)


@app.route("/")
def index():
    html = (APP_DIR / "templates" / "index.html").read_text()
    return render_template_string(html, steps=STEPS, tb_port=TENSORBOARD_PORT,
                                  defaults={"num_envs": DEFAULT_NUM_ENVS, "max_iterations": DEFAULT_MAX_ITERATIONS,
                                            "video_length": DEFAULT_VIDEO_LENGTH,
                                            "camera_azimuth": DEFAULT_CAMERA_AZIMUTH,
                                            "video_res": DEFAULT_VIDEO_RES})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
