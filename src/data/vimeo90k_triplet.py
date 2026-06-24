import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


class Vimeo90KTriplet(Dataset):
    """
    Loads triplets from Vimeo-90K triplet dataset.
    Expects structure:
      root/
        sequences/<scene>/<clip>/im1.png
                                 /im2.png
                                 /im3.png
      trainlist.txt
      testlist.txt
    """
    def __init__(self, root, split="train", transform=None, max_samples=None):
        self.root = root
        self.split = split
        self.transform = transform or T.Compose([
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

        list_file = "trainlist.txt" if split == "train" else "testlist.txt"
        list_path = os.path.join(root, list_file)
        if not os.path.isfile(list_path):
            raise FileNotFoundError(f"Missing list file: {list_path}")

        seq_root = os.path.join(self.root, "sequences")
        self.seq_root = seq_root if os.path.isdir(seq_root) else self.root

        with open(list_path, "r") as f:
            rels = [ln.strip() for ln in f if ln.strip()]

        if max_samples:
            rels = rels[:max_samples]

        valid = []
        missing = []
        for rel in rels:
            triplet_dir = os.path.join(self.seq_root, rel)
            frames = [
                os.path.join(triplet_dir, "im1.png"),
                os.path.join(triplet_dir, "im2.png"),
                os.path.join(triplet_dir, "im3.png"),
            ]
            if all(os.path.isfile(p) for p in frames):
                valid.append(rel)
            else:
                missing.append(rel)

        if not valid:
            raise FileNotFoundError(
                f"No valid triplets found under {self.root}. "
                f"Example missing sample: {missing[:1]}"
            )

        if missing:
            print(f"[Vimeo90KTriplet] Skipped {len(missing)} missing triplets; keeping {len(valid)}.")

        self.samples = valid

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rel = self.samples[idx]
        triplet_dir = os.path.join(self.seq_root, rel)
        f1 = os.path.join(triplet_dir, "im1.png")
        f2 = os.path.join(triplet_dir, "im2.png")
        f3 = os.path.join(triplet_dir, "im3.png")

        for p in (f1, f2, f3):
            if not os.path.isfile(p):
                raise FileNotFoundError(
                    f"Missing frame at runtime: {p}. "
                    "Dataset is incomplete; please rebuild or recopy the subset."
                )

        img1 = self.transform(Image.open(f1).convert("RGB"))
        img2 = self.transform(Image.open(f2).convert("RGB"))
        img3 = self.transform(Image.open(f3).convert("RGB"))
        return img1, img2, img3
