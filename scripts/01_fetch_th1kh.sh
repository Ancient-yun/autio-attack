#!/usr/bin/env bash
# Fetch the Silencer TalkingHead-1KH package and keep only what MUTE needs
# (50 portraits, their audio, vocals and source videos), without storing the 5.2 GB archive.
# Archive md5 (Yandex metadata, checked 2026-12-04): a81f416c89899fc741f097b89987fb3d
set -euo pipefail
source "$(dirname "$0")/env.sh"
OUT="$ROOT/data/raw"
mkdir -p "$OUT"
EXPECTED_MD5=a81f416c89899fc741f097b89987fb3d
api="https://cloud-api.yandex.net/v1/disk/public/resources/download?public_key=https://disk.yandex.com/d/OLe6c-cjGWiPgw&path=/th1kh.tar.gz"
href=$(curl -sS "$api" | python3 -c "import json,sys; print(json.load(sys.stdin)['href'])")

curl -sSL "$href" \
  | tee >(md5sum | cut -d' ' -f1 > "$OUT/th1kh.md5") \
  | tar -xz -C "$OUT" \
      ./th1kh/th1kh_imgs_100 ./th1kh/th1kh_100/audios ./th1kh/th1kh_100/vocals \
      ./th1kh/th1kh_100/videos ./th1kh/imgquality.json
sleep 2
got=$(cat "$OUT/th1kh.md5")
if [ "$got" != "$EXPECTED_MD5" ]; then echo "MD5 MISMATCH: $got"; exit 1; fi
echo "md5 ok ($got)"
ls "$OUT/th1kh/th1kh_imgs_100" | wc -l
du -sh "$OUT/th1kh"
