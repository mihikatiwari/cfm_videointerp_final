#!/usr/bin/env python3
"""
Create a stratified Vimeo-90K triplet subset for faster training.

Usage example (Adroit):
  python scripts/make_vimeo_subset.py \
    --root /scratch/network/as0714/vimeo90k/vimeo_triplet \
    --target 10000 \
    --out subset_10k_strat \
    --seed 42
"""
import argparse
import collections
import os
import random
import shutil


def main():
    ap = argparse.ArgumentParser(
        description="Create a stratified Vimeo-90K triplet subset."
    )
    ap.add_argument("--root", required=True, help="Path to vimeo_triplet root (has sequences/ and tri_trainlist.txt)")
    ap.add_argument("--target", type=int, default=10000, help="Number of triplets to sample")
    ap.add_argument("--out", default="subset_10k_strat", help="Output folder name under root")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--list_file", default="tri_trainlist.txt", help="List file name inside root")
    args = ap.parse_args()

    root = args.root
    seq_dir = os.path.join(root, "sequences")
    list_path = os.path.join(root, args.list_file)
    out_root = os.path.join(root, args.out)

    if not os.path.isdir(seq_dir):
        raise FileNotFoundError(f"Missing sequences dir: {seq_dir}")
    if not os.path.isfile(list_path):
        raise FileNotFoundError(f"Missing list file: {list_path}")

    with open(list_path) as f:
        paths = [ln.strip() for ln in f if ln.strip()]

    random.seed(args.seed)
    by_scene = collections.defaultdict(list)
    for rel in paths:
        scene = rel.split("/")[0]
        by_scene[scene].append(rel)

    total = len(paths)
    sampled = []
    for scene, rels in by_scene.items():
        take = max(1, int(len(rels) / total * args.target))
        sampled.extend(random.sample(rels, min(take, len(rels))))
    if len(sampled) > args.target:
        sampled = random.sample(sampled, args.target)

    print(f"Sampling {len(sampled)} triplets into {out_root}")
    for rel in sampled:
        src = os.path.join(seq_dir, rel)
        dst = os.path.join(out_root, rel)
        os.makedirs(dst, exist_ok=True)
        for fn in ("im1.png", "im2.png", "im3.png"):
            s = os.path.join(src, fn)
            d = os.path.join(dst, fn)
            if not os.path.isfile(s):
                raise FileNotFoundError(s)
            shutil.copy2(s, d)

    with open(os.path.join(out_root, "trainlist.txt"), "w") as f:
        for rel in sampled:
            f.write(rel + "\n")

    print("Done. Wrote subset list to", os.path.join(out_root, "trainlist.txt"))


if __name__ == "__main__":
    main()

