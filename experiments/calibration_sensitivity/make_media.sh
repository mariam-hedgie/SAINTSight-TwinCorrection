#!/usr/bin/env bash
# Record the default and pivot replays and build the GIFs and the difference figure.
#
#   bash make_media.sh <experiment folder> <run folder from the writeup>
#
# Needs the same environment as run_replay.py, plus ffmpeg, xwininfo and an X display.
set -euo pipefail
E=$1
RUN=$2
S=$(cd "$(dirname "$0")" && pwd)
M=$S/media
T=$(mktemp -d "$RUN/recording_XXXX")
mkdir -p "$M"

record() { # name, pivot x offset in mm
  local name=$1 log=$T/$1.log
  python3 -u "$S/run_replay.py" "$RUN/clip.csv" "$T/$name" --experiment "$E" \
    --pivot-offset-mm "$2" 0 0 > "$log" 2>&1 &
  local replay=$!
  # the first "saved;" line is the "before" snapshot, the replay starts right after it
  until grep -q '^saved;' "$log"; do
    kill -0 $replay 2>/dev/null || { cat "$log"; exit 1; }
    sleep 0.3
  done
  local id
  id=$(xwininfo -root -tree | awk '/"AMBF Simulator Window 2"/ {print $1; exit}')
  ffmpeg -v error -y -f x11grab -framerate 10 -window_id "$id" -i "${DISPLAY}" -t 31 \
    -pix_fmt yuv420p "$T/$name.mp4" < /dev/null
  wait $replay
}

record default 0
record pivot_x1mm 1

gif="split[a][b];[a]palettegen[p];[b][p]paletteuse"
label="fontsize=20:fontcolor=white:box=1:boxcolor=black@0.7:x=8:y=8"

# Left panel: CT cross-section (left half) and top view (right half), 3x speed.
view="crop=114:200:287:200,scale=342:600:flags=neighbor,setpts=PTS/3,fps=8"
ffmpeg -v error -y -i "$T/default.mp4" -i "$T/pivot_x1mm.mp4" -filter_complex \
  "[0]$view,drawtext=text='default':$label[l];[1]$view,drawtext=text='pivot +1 mm':$label[r];[l]pad=iw+12:ih:0:0:white[lp];[lp][r]hstack,$gif" \
  "$M/sim_replay.gif"

# Left eye of the real microscope video over the same 30 s.
ffmpeg -v error -y -ss 98.5 -t 30 -i "$E/recordings/20261014_175256/stereo_microscope.mp4" -filter_complex \
  "crop=iw/2:ih:0:0,scale=480:-1,setpts=PTS/3,fps=8,drawtext=text='real drilling, 3x':$label,$gif" \
  "$M/microscope.gif"

python3 "$S/make_diff_figure.py" "$RUN/default" "$RUN/pivot_x1mm" \
  "$E/input_backup/PL10_D00_box_dental.seg.nrrd" "$M/removed_difference.png"
ls -l "$M"
