"""zoo.py - loads any of the team's models from a folder (card.json + weights) and gives them ONE interface:
        m = load_model(folder);  profile = m.enroll(list_of_reference_images);  scores = m.score(profile, list_of_images)
Images are already preprocessed (128x256, uint8, ink dark on white) - see sigcore.preprocess.
Five kinds of scoring, exactly as in the notebooks of the study:
  writer_svm   - CNN features, then one SVM per person (references = positive; other writers' signatures = negative)      [Member 2]
  embed_sim    - embedding network, score = mean similarity (cosine or -distance) to the person's references               [Members 3, 4]
  pair_svm     - |f(a)-f(b)| of two signatures goes to an SVM / kNN trained on pairs; score = mean over references         [Member 1]
  oneclass_svm - frozen ViT features, one One-Class SVM per person trained on the references only                           [Member 5]
  autoenc      - autoencoder fine-tuned on the person's references; score = - reconstruction error                           [Member 5]
"""
import os, json, time, copy, random
import numpy as np

IMG_H, IMG_W = 128, 256


# ----------------------------------------------------------------------------------------------------------- hand-written features (Member 1)
def lbp_riu2(img):
    g = img.astype(np.int16); c = g[1:-1, 1:-1]
    nb = [g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:], g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2]]
    bits = np.stack([(n >= c).astype(np.uint8) for n in nb], axis=-1)
    trans = (bits != np.roll(bits, 1, axis=-1)).sum(-1)
    return np.where(trans <= 2, bits.sum(-1), 9).astype(np.uint8)

def grid_hist(codes, gh, gw, nbins):
    H, W = codes.shape; out = []
    for i in range(gh):
        for j in range(gw):
            cell = codes[i * H // gh:(i + 1) * H // gh, j * W // gw:(j + 1) * W // gw]
            h = np.bincount(cell.ravel(), minlength=nbins).astype(np.float32); out.append(h / (h.sum() + 1e-6))
    return np.concatenate(out)

def hog(img, cell=16, nb=9):
    g = (255 - img).astype(np.float32) / 255.
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]; gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy); ang = np.arctan2(gy, gx) % np.pi
    bins = np.minimum((ang / np.pi * nb).astype(int), nb - 1)
    H, W = g.shape; ch, cw = H // cell, W // cell
    hist = np.zeros((ch, cw, nb), np.float32)
    for i in range(ch):
        for j in range(cw):
            sl = (slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
            hist[i, j] = np.bincount(bins[sl].ravel(), weights=mag[sl].ravel(), minlength=nb)
    blocks = []
    for i in range(ch - 1):
        for j in range(cw - 1):
            v = hist[i:i + 2, j:j + 2].ravel(); blocks.append(v / np.sqrt((v ** 2).sum() + 1e-6))
    return np.concatenate(blocks)

def geom(img):
    ink = img < 128; H, W = ink.shape; ys, xs = np.where(ink); n = max(1, ink.sum())
    cy, cx = (ys.mean() / H, xs.mean() / W) if len(ys) else (0.5, 0.5)
    rowp = ink.reshape(16, H // 16, W).sum((1, 2)) / n
    colp = ink.reshape(H, 32, W // 32).sum((0, 2)) / n
    return np.concatenate([[ink.mean(), cy, cx], rowp, colp]).astype(np.float32)

def hog_lbp_features(img):
    return np.concatenate([hog(img), grid_hist(lbp_riu2(img), 4, 8, 10), geom(img)])


# ----------------------------------------------------------------------------------------------------------- networks (same code as the notebooks)
def _torch():
    import torch, torch.nn as nn, torch.nn.functional as F
    return torch, nn, F

def build_net(arch):
    torch, nn, F = _torch()
    if arch == "cnn5":                                   # Member 2 scratch: 5 conv blocks -> 256-d feature
        class Net5(nn.Module):
            def __init__(s, emb=256):
                super().__init__(); L = []; c = 1
                for o in [16, 32, 64, 96, 128]:
                    L += [nn.Conv2d(c, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]; c = o
                s.f = nn.Sequential(*L); s.pool = nn.AdaptiveAvgPool2d((2, 4))
                s.fc = nn.Sequential(nn.Flatten(), nn.Linear(128 * 8, emb), nn.ReLU(), nn.Dropout(0.3))
            def forward(s, x): return s.fc(s.pool(s.f(x)))
        return Net5()
    if arch == "resnet18_feat":                          # Member 2 pretrained: ResNet18 without its classifier
        import torchvision
        b = torchvision.models.resnet18(weights=None); b.fc = nn.Identity(); return b
    if arch == "resnet50_feat":                          # Member 1 pretrained: frozen ResNet50 embeddings
        import torchvision
        b = torchvision.models.resnet50(weights=None); b.fc = nn.Identity(); return b
    if arch == "siamese_cnn":                            # Member 3 scratch (SigNet-style)
        L = []; c = 1
        for o in [16, 32, 64, 96, 128]:
            L += [nn.Conv2d(c, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]; c = o
        return nn.Sequential(*L, nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten(), nn.Linear(128 * 8, 256), nn.ReLU(), nn.Linear(256, 128))
    if arch == "siamese_resnet18":                       # Member 3 pretrained
        import torchvision
        b = torchvision.models.resnet18(weights=None); d = b.fc.in_features
        b.fc = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 128)); return b
    if arch == "multiscale":                             # Member 4 scratch
        def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        class MultiScale(nn.Module):
            def __init__(s, dim=128):
                super().__init__(); ch = [16, 32, 64, 128]
                s.blocks = nn.ModuleList([block(1, ch[0]), block(ch[0], ch[1]), block(ch[1], ch[2]), block(ch[2], ch[3])])
                s.pool = nn.AdaptiveAvgPool2d((2, 4)); s.proj = nn.Linear(sum(ch) * 8, dim)
            def forward(s, x):
                f = []
                for b in s.blocks:
                    x = b(x); f.append(s.pool(x).flatten(1))
                return F.normalize(s.proj(torch.cat(f, 1)), dim=1)
        return MultiScale()
    if arch in ("vit_embedder", "vit_frozen"):           # Member 4 pretrained (fine-tuned + head) / Member 5 pretrained (frozen, no head)
        import timm
        name = "vit_base_patch16_224"
        if arch == "vit_frozen": return timm.create_model(name, pretrained=False, num_classes=0)
        class Embedder(nn.Module):
            def __init__(s, dim=128):
                super().__init__(); s.b = timm.create_model(name, pretrained=False, num_classes=0); s.head = nn.Linear(s.b.num_features, dim)
            def forward(s, x): return F.normalize(s.head(s.b(x)), dim=1)
        return Embedder()
    if arch == "ae":                                     # Member 5 scratch autoencoder
        class AE(nn.Module):
            def __init__(s, z=64):
                super().__init__()
                s.enc = nn.Sequential(nn.Conv2d(1, 16, 4, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
                                      nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(128 * (IMG_H // 16) * (IMG_W // 16), z))
                s.fc = nn.Linear(z, 128 * (IMG_H // 16) * (IMG_W // 16))
                s.dec = nn.Sequential(nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
                                      nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(16, 1, 4, 2, 1), nn.Sigmoid())
            def forward(s, x): return s.dec(s.fc(s.enc(x)).view(-1, 128, IMG_H // 16, IMG_W // 16))
        return AE()
    raise ValueError(arch)


class Backbone:
    """A network + the right input preparation; embed(list of images) -> numpy (n, d)."""
    def __init__(self, folder, arch, prep, weights="model.pt", device="cpu", l2=False):
        torch, nn, F = _torch()
        self.torch, self.F, self.device, self.prep_kind, self.l2 = torch, F, device, prep, l2
        self.net = build_net(arch)
        self.net.load_state_dict(torch.load(os.path.join(folder, weights), map_location="cpu"))
        self.net = self.net.to(device).eval()
        if prep == "imagenet":
            self.m = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1); self.s = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        elif prep == "vit":
            import timm
            cfg = timm.data.resolve_data_config({}, model=timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0))
            self.m = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1); self.s = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)

    def to_batch(self, imgs):
        return self.torch.from_numpy(np.stack([np.asarray(i, np.uint8) for i in imgs])).float().div(255.).unsqueeze(1).to(self.device)

    def prep(self, x):
        if self.prep_kind == "id": return x
        if self.prep_kind == "imagenet": return (x.repeat(1, 3, 1, 1) - self.m) / self.s
        x = self.F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        return (x - self.m) / self.s

    def embed(self, imgs, bs=16):
        out = []
        with self.torch.no_grad():
            for s in range(0, len(imgs), bs):
                z = self.net(self.prep(self.to_batch(imgs[s:s + bs]))).float()
                if self.l2: z = self.F.normalize(z, dim=1)
                out.append(z.cpu().numpy())
        return np.concatenate(out)


class Profile:
    def __init__(self, **kw): self.__dict__.update(kw)


# ----------------------------------------------------------------------------------------------------------- the five kinds
class Zoo:
    def __init__(self, folder, card, device="cpu"):
        self.folder, self.card, self.device = folder, card, device
        self.id, self.kind = card["id"], card["kind"]
        self.threshold = float(card["threshold"])
        getattr(self, "_init_" + self.kind)()

    # ---- writer_svm
    def _init_writer_svm(self):
        c = self.card; self.bb = Backbone(self.folder, c["arch"], c["prep"], device=self.device)
        bank = np.load(os.path.join(self.folder, "bank.npz")); self.F_gen = bank["F_gen"].astype(np.float32)
        self.F_forg = bank["F_forg"].astype(np.float32) if "F_forg" in bank.files else None
        self.mu, self.sd = self.F_gen.mean(0), self.F_gen.std(0) + 1e-6
    def _enroll_writer_svm(self, refs):
        from sklearn.svm import SVC
        rng = np.random.RandomState(0); Fz = (self.bb.embed(refs) - self.mu) / self.sd
        neg = self.F_gen[rng.choice(len(self.F_gen), min(300, len(self.F_gen)), replace=False)]
        if self.F_forg is not None and self.card.get("use_forg", True):
            neg = np.concatenate([neg, self.F_forg[rng.choice(len(self.F_forg), min(300, len(self.F_forg)), replace=False)]])
        negz = (neg - self.mu) / self.sd
        svm = SVC(kernel="rbf", C=float(self.card.get("C", 1.0)), gamma="scale", class_weight="balanced").fit(np.concatenate([Fz, negz]), np.r_[np.ones(len(Fz)), np.zeros(len(negz))])
        return Profile(svm=svm)
    def _score_writer_svm(self, p, imgs): return p.svm.decision_function((self.bb.embed(imgs) - self.mu) / self.sd)

    # ---- embed_sim
    def _init_embed_sim(self):
        c = self.card; self.bb = Backbone(self.folder, c["arch"], c["prep"], device=self.device, l2=True)
    def _enroll_embed_sim(self, refs): return Profile(Z=self.bb.embed(refs))
    def _score_embed_sim(self, p, imgs):
        Z = self.bb.embed(imgs)
        if self.card["sim"] == "cos": return (Z @ p.Z.T).mean(1)
        return -np.linalg.norm(Z[:, None, :] - p.Z[None, :, :], axis=2).mean(1)

    # ---- pair_svm  (feature = hand-written HOG/LBP, or frozen ResNet50)
    def _init_pair_svm(self):
        import pickle
        c = self.card
        if c["feat"] == "hoglbp":
            st = np.load(os.path.join(self.folder, "norm.npz")); self.fmu, self.fsd = st["mu"], st["sd"]; self.bb = None
        else:
            self.bb = Backbone(self.folder, "resnet50_feat", "imagenet", device=self.device, l2=True)
        if c["clf"] == "svm":
            self.clf = pickle.load(open(os.path.join(self.folder, "clf.pkl"), "rb"))
        else:
            d = np.load(os.path.join(self.folder, "knn.npz")); self.kP, self.kY = d["P"].astype(np.float32), d["Y"].astype(np.float32); self.kn2 = (self.kP ** 2).sum(1)[None, :]
    def _feat_pair(self, imgs):
        if self.bb is None: return (np.stack([hog_lbp_features(np.asarray(i, np.uint8)) for i in imgs]) - self.fmu) / self.fsd
        return self.bb.embed(imgs)
    def _enroll_pair_svm(self, refs): return Profile(R=self._feat_pair(refs))
    def _knn_score(self, Q, k=7):
        Q = Q.astype(np.float32); d = (Q ** 2).sum(1)[:, None] - 2 * Q @ self.kP.T + self.kn2
        d = np.sqrt(np.maximum(d, 0)); nn_ = np.argpartition(d, k, axis=1)[:, :k]
        dd = np.take_along_axis(d, nn_, 1); w = 1.0 / (dd + 1e-3)
        return (self.kY[nn_] * w).sum(1) / w.sum(1)
    def _score_pair_svm(self, p, imgs):
        Q = self._feat_pair(imgs); out = np.zeros(len(Q))
        for i, q in enumerate(Q):
            P = np.abs(q[None, :] - p.R)
            out[i] = (self.clf.decision_function(P) if self.card["clf"] == "svm" else self._knn_score(P)).mean()
        return out

    # ---- oneclass_svm
    def _init_oneclass_svm(self): self.bb = Backbone(self.folder, "vit_frozen", "vit", weights="vit.pt", device=self.device, l2=True)
    def _enroll_oneclass_svm(self, refs):
        from sklearn.svm import OneClassSVM
        g = self.card.get("gamma", "scale"); g = g if isinstance(g, str) else float(g)
        return Profile(oc=OneClassSVM(kernel="rbf", nu=float(self.card.get("nu", 0.1)), gamma=g).fit(self.bb.embed(refs)))
    def _score_oneclass_svm(self, p, imgs): return p.oc.decision_function(self.bb.embed(imgs))

    # ---- autoenc
    def _init_autoenc(self):
        torch, nn, F = _torch(); self.torch, self.F = torch, F
        self.base = build_net("ae"); self.base.load_state_dict(torch.load(os.path.join(self.folder, "model.pt"), map_location="cpu")); self.base = self.base.to(self.device).eval()
    def _batch(self, imgs): return self.torch.from_numpy(np.stack([np.asarray(i, np.uint8) for i in imgs])).float().div(255.).unsqueeze(1).to(self.device)
    def _recon_loss(self, ae, x, ink_w=10.0):
        r = ae(x); w = 1 + ink_w * (1 - x); return (w * (r - x) ** 2).flatten(1).mean(1)
    def _enroll_autoenc(self, refs):
        torch = self.torch; ae = copy.deepcopy(self.base); x0 = self._batch(refs)
        opt = torch.optim.Adam(ae.parameters(), lr=5e-4); torch.manual_seed(0)
        for _ in range(int(self.card.get("epochs", 40))):
            ae.train(); x = torch.roll(x0, shifts=(random.randint(-6, 6), random.randint(-12, 12)), dims=(2, 3))
            loss = self._recon_loss(ae, x).mean(); opt.zero_grad(); loss.backward(); opt.step()
        return Profile(ae=ae.eval())
    def _score_autoenc(self, p, imgs):
        with self.torch.no_grad(): return -self._recon_loss(p.ae, self._batch(imgs)).cpu().numpy()

    # ---- public API
    def enroll(self, refs):
        t0 = time.perf_counter(); p = getattr(self, "_enroll_" + self.kind)(refs); p.enroll_s = time.perf_counter() - t0; return p
    def score(self, profile, imgs): return np.asarray(getattr(self, "_score_" + self.kind)(profile, imgs), float)


def _legacy_card(folder):
    """The deploy folder written by the final-model notebook (config.json + model.pt + bank.npz) is the Member 2 ResNet18 v2 model."""
    cfg = json.load(open(os.path.join(folder, "config.json")))
    return dict(id="m2_pretrained_resnet18_ft_svm_hardneg_v2", kind="writer_svm", arch="resnet18_feat", prep="imagenet", C=cfg["C"], use_forg=True, threshold=cfg["threshold"])

def discover(root, device="cpu"):
    """Find every model folder under `root` (models/<id>/card.json) plus a legacy deploy folder (root itself with config.json)."""
    infos = json.load(open(os.path.join(root, "model_info.json"))) if os.path.exists(os.path.join(root, "model_info.json")) else {}
    cv = json.load(open(os.path.join(root, "cv_stats.json"))) if os.path.exists(os.path.join(root, "cv_stats.json")) else {}
    found = {}
    cands = [os.path.dirname(p) for p in sorted(__import__("glob").glob(os.path.join(root, "models", "*", "card.json")))]
    if os.path.exists(os.path.join(root, "config.json")) and os.path.exists(os.path.join(root, "model.pt")): cands.append(root)
    for f in cands:
        try:
            card = json.load(open(os.path.join(f, "card.json"))) if os.path.exists(os.path.join(f, "card.json")) else _legacy_card(f)
            if card["id"] in cv: card["threshold"] = cv[card["id"]]["threshold"]
            elif "threshold" not in card: continue
            found[card["id"]] = dict(folder=f, card=card, info=infos.get(card["id"], {}), cv=cv.get(card["id"], {}))
        except Exception as e:
            print("skipping", f, "->", e)
    return found
