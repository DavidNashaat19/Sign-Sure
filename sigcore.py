"""sigcore.py - the verification pipeline used by the GUI and by the final-model notebook (same code in both places).

Pipeline (identical to the best model of the study, "ResNet18 fine-tuned + per-writer SVM with forgery negatives"):
  signature image -> grayscale -> Otsu binarisation -> crop to ink -> resize/pad to 128x256
  -> fine-tuned ResNet18 (512-d embedding) -> z-score with the training bank
  -> per-person RBF-SVM trained on the person's reference signatures (positives) against genuine signatures and
     skilled forgeries of the training writers (negatives) -> decision score. Accept when score >= threshold.
"""
import os, json, time
import numpy as np
from PIL import Image

IMG_H, IMG_W = 128, 256


def preprocess(gray):
    """2-D uint8 array -> Otsu-binarised, cropped to the ink, resized and padded to (IMG_H, IMG_W). ink=0, background=255."""
    from skimage.filters import threshold_otsu
    g = np.asarray(gray, dtype=np.uint8)
    if max(g.shape) < 1000:      # small picture: enlarge first, so the final shrink gives the same soft strokes as a big scan (makes the result independent of the picture size)
        f = 1200.0 / max(g.shape)
        g = np.array(Image.fromarray(g).resize((int(g.shape[1] * f), int(g.shape[0] * f)), Image.BICUBIC))
    thr = threshold_otsu(g) if g.max() > g.min() else 127
    ink = g <= thr
    ys, xs = np.where(ink)
    out = np.full((IMG_H, IMG_W), 255, np.uint8)
    if len(ys) == 0:
        return out
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = ink.shape
    s = min((IMG_H - 8) / h, (IMG_W - 8) / w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    img = Image.fromarray(((~ink) * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)
    y0, x0 = (IMG_H - nh) // 2, (IMG_W - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = np.array(img)
    return out


def to_gray(x, camera=False):
    """Accepts a file path, PIL image, numpy array (HxW, HxWx3, HxWx4) or a Gradio editor dict. Returns a 2-D uint8 array.
    camera=True also removes uneven lighting / paper shadows (divides by a blurred copy of the picture)."""
    if x is None:
        return None
    if isinstance(x, dict):                      # gradio ImageEditor / Sketchpad
        x = x.get("composite") if x.get("composite") is not None else x.get("background")
        if x is None:
            return None
    if isinstance(x, str):
        x = Image.open(x)
    if isinstance(x, Image.Image):
        x = np.array(x.convert("RGBA")) if x.mode in ("RGBA", "LA", "P") else np.array(x.convert("RGB"))
    a = np.asarray(x)
    if a.ndim == 3 and a.shape[2] == 4:          # transparent background -> white
        alpha = a[..., 3:4].astype(float) / 255.0
        a = (a[..., :3].astype(float) * alpha + 255.0 * (1 - alpha))
    if a.ndim == 3:
        a = a[..., :3].astype(float).mean(2)
    g = np.clip(a, 0, 255).astype(np.uint8)
    if camera:
        from skimage.filters import gaussian
        bg = gaussian(g.astype(float), sigma=max(g.shape) / 20.0, preserve_range=True)
        g = np.clip(g.astype(float) / (bg + 1e-3) * 235.0, 0, 255).astype(np.uint8)
    return g


def eer_from_scores(scores, labels):
    scores = np.asarray(scores, float); labels = np.asarray(labels)
    gen, forg = np.sort(scores[labels == 1]), np.sort(scores[labels == 0]); thr = np.unique(scores)
    frr = np.searchsorted(gen, thr, side="left") / len(gen)
    far = 1 - np.searchsorted(forg, thr, side="left") / len(forg)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thr[i]), float(far[i]), float(frr[i])


class Profile:
    """One enrolled person: the SVM trained on their reference signatures."""
    def __init__(self, svm, n_refs, name=""):
        self.svm, self.n_refs, self.name = svm, n_refs, name


class Verifier:
    def __init__(self, deploy_dir=".", device=None, pretrained_backbone=False):
        import torch, torchvision
        self.torch = torch
        self.dir = deploy_dir
        self.cfg = json.load(open(os.path.join(deploy_dir, "config.json")))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        b = getattr(torchvision.models, self.cfg["backbone"])(weights=None)
        b.fc = torch.nn.Identity()
        b.load_state_dict(torch.load(os.path.join(deploy_dir, "model.pt"), map_location="cpu"))
        self.net = b.to(self.device).eval()
        bank = np.load(os.path.join(deploy_dir, "bank.npz"))
        self.F_gen, self.F_forg = bank["F_gen"].astype(np.float32), bank["F_forg"].astype(np.float32)
        self.mu, self.sd = self.F_gen.mean(0), self.F_gen.std(0) + 1e-6
        self.threshold = float(self.cfg["threshold"])
        self._m = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._s = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    # ---- features -------------------------------------------------------------------------------------------
    def embed(self, processed):
        """processed: list/array of (128,256) uint8 images already passed through preprocess()."""
        torch = self.torch
        X = np.stack([np.asarray(p, np.uint8) for p in processed])
        out = []
        with torch.no_grad():
            for s in range(0, len(X), 32):
                x = torch.from_numpy(X[s:s + 32]).float().div(255.).unsqueeze(1).to(self.device)
                x = (x.repeat(1, 3, 1, 1) - self._m) / self._s
                out.append(self.net(x).float().cpu().numpy())
        return np.concatenate(out)

    def prepare(self, imgs, camera=False, already_processed=False):
        if already_processed:
            return [np.asarray(i, np.uint8) for i in imgs]
        return [preprocess(to_gray(i, camera=camera)) for i in imgs]

    # ---- enrol / score ----------------------------------------------------------------------------------------
    def enroll(self, imgs, name="", camera=False, already_processed=False, seed=0, n_gen_neg=300, n_forg_neg=300):
        from sklearn.svm import SVC
        rng = np.random.RandomState(seed)
        Fz = (self.embed(self.prepare(imgs, camera, already_processed)) - self.mu) / self.sd
        neg = np.concatenate([self.F_gen[rng.choice(len(self.F_gen), min(n_gen_neg, len(self.F_gen)), replace=False)],
                              self.F_forg[rng.choice(len(self.F_forg), min(n_forg_neg, len(self.F_forg)), replace=False)]])
        negz = (neg - self.mu) / self.sd
        Xtr = np.concatenate([Fz, negz]); ytr = np.r_[np.ones(len(Fz)), np.zeros(len(negz))]
        svm = SVC(kernel="rbf", C=float(self.cfg["C"]), gamma="scale", class_weight="balanced").fit(Xtr, ytr)
        return Profile(svm, len(Fz), name)

    def score(self, profile, imgs, camera=False, already_processed=False):
        Fz = (self.embed(self.prepare(imgs, camera, already_processed)) - self.mu) / self.sd
        return profile.svm.decision_function(Fz)

    def verify(self, profile, img, threshold=None, camera=False):
        """Returns (accepted, score, milliseconds). The timer covers preprocessing + embedding + SVM."""
        t0 = time.perf_counter()
        s = float(self.score(profile, [img], camera=camera)[0])
        ms = (time.perf_counter() - t0) * 1000
        thr = self.threshold if threshold is None else threshold
        return s >= thr, s, ms
