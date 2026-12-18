#!/usr/bin/env python3
"""
Étape C1 : montage côte à côte de la vidéo d'origine (A1) et du robot entraîné (B4).

Sortie : 1920x1080, 50 images/s, sans son. Chaque moitié fait 960x1080 :
- à gauche, la vidéo d'origine, recadrée au centre (ou complétée de noir si elle est étroite) ;
- à droite, la vidéo du robot, zoomée sur le robot pour qu'il ait à peu près la taille du danseur.
Les deux commencent au même instant (B4 démarre au début du mouvement) ; la durée est celle
de la plus courte des deux.

Usage :
    python montage.py --source a1.mp4 --robot b4.mp4 --output montage.mp4 [--zoom 1.4]
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

POLICE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FPS = 50
FONDU = 0.5


def duree(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"Vidéo illisible : {path}\n{out.stderr}")
    return float(json.loads(out.stdout)["format"]["duration"])


def etiquette(fichier_texte):
    return (f"drawtext=fontfile={POLICE}:textfile={fichier_texte}:fontsize=42:fontcolor=white:"
            "box=1:boxcolor=black@0.55:boxborderw=16:x=(w-tw)/2:y=h-th-28")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="Vidéo d'origine préparée (A1)")
    ap.add_argument("--robot", required=True, help="Vidéo du robot entraîné (B4)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--zoom", type=float, default=1.4, help="Zoom sur le robot (1 = cadrage de B4)")
    ap.add_argument("--label-source", default="Vidéo d'origine")
    ap.add_argument("--label-robot", default="Robot G1 entraîné")
    args = ap.parse_args()

    d_src, d_rob = duree(args.source), duree(args.robot)
    d = min(d_src, d_rob)
    print(f"Vidéo d'origine : {d_src:.1f} s, robot : {d_rob:.1f} s, montage : {d:.1f} s", flush=True)
    if d_rob + 0.5 < d_src:
        print(f"  La vidéo du robot est plus courte : relance B4 avec une longueur de {int(d_src * 50) + 1}"
              " images pour avoir toute la danse.", flush=True)

    z = max(1.0, args.zoom)
    with tempfile.TemporaryDirectory() as tmp:
        t1, t2 = Path(tmp) / "gauche.txt", Path(tmp) / "droite.txt"
        t1.write_text(args.label_source, encoding="utf-8")
        t2.write_text(args.label_robot, encoding="utf-8")
        gauche = (f"[0]fps={FPS},scale=-2:1080,crop='min(iw,960)':1080,pad=960:1080:(ow-iw)/2:0,setsar=1,"
                  f"{etiquette(t1)}[a]")
        # Robot : zone de hauteur ih/zoom, format 960x1080, centrée, pieds gardés en bas du cadre.
        droite = (f"[1]fps={FPS},crop='ih/{z}*8/9':'ih/{z}':'(iw-ih/{z}*8/9)/2':'ih*0.95-ih/{z}',"
                  f"scale=960:1080:flags=lanczos,setsar=1,{etiquette(t2)}[b]")
        fin = (f"[a][b]hstack,drawbox=x=958:y=0:w=4:h=ih:color=white@0.35:t=fill,trim=duration={d:.3f},"
               f"fade=t=in:d={FONDU},fade=t=out:st={max(0.0, d - FONDU):.3f}:d={FONDU},format=yuv420p")
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out.with_name(out.stem + ".en_cours.mp4")
        cmd = ["ffmpeg", "-v", "error", "-stats", "-y", "-i", args.source, "-i", args.robot,
               "-filter_complex", f"{gauche};{droite};{fin}", "-an", "-r", str(FPS),
               "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-movflags", "+faststart", str(tmp_out)]
        print("Montage :", " ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode != 0:
            raise SystemExit("Échec du montage ffmpeg.")
        os.replace(tmp_out, out)
    print(f"Montage prêt : {out} ({duree(out):.1f} s, 1920x1080)", flush=True)


if __name__ == "__main__":
    main()
