#!/usr/bin/env bash
set -euo pipefail

root="${1:-data/flickr8k}"
mirror=https://github.com/jbrownlee/Datasets/releases/download/Flickr8k
mkdir -p "$root"

download() {
    local archive="$root/$1"
    if [[ ! -f "$archive" ]]; then
        curl --fail --location --retry 3 "$mirror/$1" --output "$archive.part"
        unzip -tq "$archive.part"
        mv "$archive.part" "$archive"
    fi
}

if [[ ! -d "$root/Flicker8k_Dataset" || ! -f "$root/.images-extracted" ]]; then
    download Flickr8k_Dataset.zip
    unzip -oq "$root/Flickr8k_Dataset.zip" 'Flicker8k_Dataset/*' -d "$root"
    touch "$root/.images-extracted"
fi

if [[ ! -d "$root/Flickr8k_text" || ! -f "$root/.text-extracted" ]]; then
    download Flickr8k_text.zip
    mkdir -p "$root/Flickr8k_text"
    unzip -oqj "$root/Flickr8k_text.zip" '*.txt' -x '__MACOSX/*' -d "$root/Flickr8k_text"
    touch "$root/.text-extracted"
fi
