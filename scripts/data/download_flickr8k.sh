#!/usr/bin/env bash
set -euo pipefail

root="${1:-data/flickr8k}"
mirror=https://github.com/jbrownlee/Datasets/releases/download/Flickr8k
mkdir -p "$root"

download() {
    local archive="$root/$1"
    if [[ ! -f "$archive" ]]; then
        if [[ ! -f "$archive.part" ]] || ! python3 -c 'import sys, zipfile; sys.exit(not zipfile.is_zipfile(sys.argv[1]))' "$archive.part"; then
            curl --fail --location --retry 3 "$mirror/$1" --output "$archive.part"
        fi
        mv "$archive.part" "$archive"
    fi
}

if [[ ! -d "$root/Flicker8k_Dataset" || ! -f "$root/.images-extracted" ]]; then
    download Flickr8k_Dataset.zip
    python3 -m zipfile -e "$root/Flickr8k_Dataset.zip" "$root"
    test -d "$root/Flicker8k_Dataset"
    touch "$root/.images-extracted"
fi

if [[ ! -d "$root/Flickr8k_text" || ! -f "$root/.text-extracted" ]]; then
    download Flickr8k_text.zip
    python3 -m zipfile -e "$root/Flickr8k_text.zip" "$root/Flickr8k_text"
    test -f "$root/Flickr8k_text/Flickr8k.token.txt"
    touch "$root/.text-extracted"
fi
