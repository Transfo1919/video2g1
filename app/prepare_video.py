#!/usr/bin/env python3
"""
Étape A1 : prépare la vidéo source pour PromptHMR.

Source : un lien (YouTube ou tout site pris en charge par yt-dlp) ou un fichier local.
Sortie : un .mp4 H.264, sans son, à 30 images/s, 1080 lignes au plus.

Pourquoi 30 images/s : GMR (gvhmr_to_robot.py) considère toujours le mouvement à 30 images/s.
Une vidéo à 60 images/s donnerait un geste deux fois trop lent.

Usage :
    python prepare_video.py --url <lien> --output <sortie.mp4> --workdir <dossier> [--start 1:05] [--end 1:20]
    python prepare_video.py --input <fichier> --output <sortie.mp4> --workdir <dossier> [--start 5] [--end 12.5]
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

TARGET_FPS = 30
MAX_HEIGHT = 1080
LONG_CLIP_S = 60


def parse_time(value):
    """'83', '83.5', '1:23', '0:01:23' -> secondes (float). Vide -> None."""
    if value is None or str(value).strip() == "":
        return None
    parts = str(value).strip().replace(",", ".").split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise SystemExit(f"Temps illisible : « {value} » (formats acceptés : 83, 1:23, 0:01:23)")
    secs = 0.0
    for n in nums:
        secs = secs * 60 + n
    return secs


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=width,height,r_frame_rate:format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"Fichier vidéo illisible : {path}\n{out.stderr}")
    info = json.loads(out.stdout)
    st = (info.get("streams") or [{}])[0]
    num, _, den = st.get("r_frame_rate", "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0
    return {"width": st.get("width"), "height": st.get("height"), "fps": round(fps, 2),
            "duration": float(info.get("format", {}).get("duration") or 0)}


def download(url, start, end, workdir):
    workdir.mkdir(parents=True, exist_ok=True)
    for old in workdir.glob("telechargement.*"):
        old.unlink()
    cmd = [sys.executable, "-m", "yt_dlp", "--no-playlist", "--js-runtimes", "node",
           "-S", f"res:{MAX_HEIGHT},ext:mp4:m4a", "--merge-output-format", "mp4",
           "-o", str(workdir / "telechargement.%(ext)s"), "--print", "before_dl:Titre : %(title)s",
           "--print", "before_dl:Durée totale : %(duration_string)s", "--no-simulate", "--newline"]
    if start is not None or end is not None:
        # On ne télécharge que l'extrait utile (bien plus rapide sur une longue vidéo).
        cmd += ["--download-sections", f"*{start or 0}-{end if end is not None else 'inf'}",
                "--force-keyframes-at-cuts"]
    cmd.append(url)
    print("Téléchargement :", url, flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit("Échec du téléchargement (lien privé, supprimé, ou réservé à une région ?).")
    files = [f for f in workdir.glob("telechargement.*") if f.suffix not in (".part", ".ytdl")]
    if not files:
        raise SystemExit("Téléchargement terminé mais aucun fichier trouvé.")
    return max(files, key=lambda f: f.stat().st_mtime)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--url")
    src.add_argument("--input")
    ap.add_argument("--output", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()

    start, end = parse_time(args.start), parse_time(args.end)
    if start is not None and end is not None and end <= start:
        raise SystemExit(f"La fin ({args.end}) doit être après le début ({args.start}).")
    workdir, output = Path(args.workdir), Path(args.output)

    if args.url:
        source = download(args.url, start, end, workdir)
        start = end = None  # déjà découpé au téléchargement
    else:
        source = Path(args.input).resolve()
        if not source.exists():
            raise SystemExit(f"Fichier introuvable : {source}")

    info = probe(source)
    print(f"Source : {info['width']}x{info['height']}, {info['fps']} images/s, {info['duration']:.1f} s", flush=True)
    if start is not None and start >= info["duration"]:
        raise SystemExit(f"Le début ({start:.1f} s) est après la fin de la vidéo ({info['duration']:.1f} s).")

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.stem + ".preparation.mp4")
    cmd = ["ffmpeg", "-v", "error", "-stats", "-y"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(source)]
    if end is not None:
        cmd += ["-t", f"{end - (start or 0):.3f}"]
    cmd += ["-an", "-vf", f"fps={TARGET_FPS},scale=-2:'min({MAX_HEIGHT},ih)'",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(tmp)]
    print("Conversion :", " ".join(cmd), flush=True)
    if subprocess.run(cmd).returncode != 0:
        raise SystemExit("Échec de la conversion ffmpeg.")
    # os.replace remplace un éventuel lien symbolique sans toucher au fichier qu'il pointait.
    os.replace(tmp, output)

    out = probe(output)
    print(f"Vidéo prête : {output}", flush=True)
    print(f"  {out['width']}x{out['height']}, {out['fps']} images/s, {out['duration']:.1f} s", flush=True)
    if out["duration"] > LONG_CLIP_S:
        print(f"  Attention : plus de {LONG_CLIP_S} s. L'extraction et l'entraînement seront longs ;"
              " un extrait court (10 à 30 s) est conseillé.", flush=True)


if __name__ == "__main__":
    main()
