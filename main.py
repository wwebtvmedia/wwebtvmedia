"""
wwebtvmedia — deux générateurs pilotés par un prompt texte.

1. IMAGES : VAE conditionné par prompt + flow matching latent (CIFAR-10).
   Un encodeur de texte byte-level remplace l'embedding de classe ; les
   captions d'entraînement sont synthétisées à partir des 10 classes.
   L'export ONNX embarque l'encodeur de texte, l'intégration RK4 et le
   décodeur dans un seul graphe à batch dynamique.

2. CODE : transformer décodeur byte-level entraîné sur des paires
   (prompt, code) au format JSONL — voir data/code_pairs.jsonl.
   La perte n'est appliquée que sur la partie code (après le séparateur).

CLI :
  python main.py train-image   [--vae-epochs 15 --drift-epochs 30]
  python main.py train-code    [--data data/code_pairs.jsonl --epochs 100]
  python main.py generate-image --prompt "une photo de chat" --n 8
  python main.py generate-code  --prompt "écris une fonction fibonacci"
  python main.py export-onnx
"""

import argparse
import json
import math
import os

import matplotlib
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as T
import torchvision.utils as vutils
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if not IN_COLAB and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")  # environnement sans écran : on sauvegarde, sans afficher
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"

# Tokenisation byte-level partagée (aucun vocabulaire externe à télécharger)
PAD, BOS, SEP, EOS = 0, 1, 2, 3
BYTE_OFFSET = 4
VOCAB_SIZE = 256 + BYTE_OFFSET
MAX_PROMPT_LEN = 64          # longueur (fixe) des prompts côté image
MAX_CODE_LEN = 1024          # longueur max prompt+code côté code (~250 insns RV64)

# Générateur d'images
LATENT_CHANNELS = 4
LATENT_HW = 8                # 32x32 avec deux réductions de moitié -> 8x8
COND_DIM = 128
BATCH_SIZE = 128
VAE_EPOCHS = 15
DRIFT_EPOCHS = 30
LR_VAE = 1e-3
LR_DRIFT = 2e-4
BETA_KL = 1e-3
EMA_DECAY = 0.999
GRAD_CLIP = 1.0
ODE_STEPS = 20               # pas RK4 déroulés dans le graphe ONNX
IMG_CKPT = "image_checkpoint.pth"
ONNX_PATH = "wwebtvmedia_image_generator.onnx"
SAMPLES_PATH = "samples_grid.png"

# Générateur de code
CODE_DIM = 384
CODE_HEADS = 8
CODE_LAYERS = 6
CODE_EPOCHS = 100
CODE_BATCH = 16
LR_CODE = 3e-4
CODE_CKPT = "code_checkpoint.pth"
CODE_DATA = "data/code_pairs.jsonl"
ONNX_CODE_PATH = "wwebtvmedia_code_generator.onnx"
NEG_INF = -1e9              # masque additif ONNX (évite les NaN de -inf)

NUM_WORKERS = min(4, os.cpu_count() or 2)

CIFAR10_CLASSES = ["avion", "automobile", "oiseau", "chat", "cerf",
                   "chien", "grenouille", "cheval", "bateau", "camion"]
CAPTION_TEMPLATES = ["une photo de {}", "une image de {}", "{}"]


# --- TOKENISATION BYTE-LEVEL ---
def text_to_ids(s):
    return [b + BYTE_OFFSET for b in s.encode("utf-8")]


def ids_to_text(ids):
    return bytes(i - BYTE_OFFSET for i in ids if i >= BYTE_OFFSET).decode(
        "utf-8", errors="replace")


def encode_prompt(s, max_len=MAX_PROMPT_LEN):
    """[BOS] texte [EOS], tronqué puis complété par PAD -> tenseur [max_len]."""
    ids = [BOS] + text_to_ids(s)[: max_len - 2] + [EOS]
    ids += [PAD] * (max_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)


# --- ENCODEUR DE TEXTE (conditionnement des images) ---
class TextEncoder(nn.Module):
    """Petit transformer encodeur byte-level -> vecteur de conditionnement."""

    def __init__(self, vocab=VOCAB_SIZE, dim=COND_DIM, max_len=MAX_PROMPT_LEN,
                 layers=2, heads=4):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim, padding_idx=PAD)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 4, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(dim, dim)

    def forward(self, ids):
        pad_mask = ids == PAD
        h = self.tok(ids) + self.pos[:, : ids.size(1)]
        h = self.enc(h, src_key_padding_mask=pad_mask)
        keep = (~pad_mask).unsqueeze(-1).float()
        pooled = (h * keep).sum(1) / keep.sum(1).clamp_min(1e-5)
        return self.out(pooled)


# --- BRIQUES IMAGE ---
class TimeEmbedding(nn.Module):
    """Embedding sinusoïdal du temps t ∈ [0,1], suivi d'un petit MLP."""

    def __init__(self, dim):
        super().__init__()
        half = dim // 2
        freqs = torch.exp(torch.linspace(math.log(1.0), math.log(1000.0), half))
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        args = t.float().view(-1, 1) * self.freqs.view(1, -1)
        return self.mlp(torch.cat([torch.sin(args), torch.cos(args)], dim=-1))


class ResFiLMBlock(nn.Module):
    """Bloc résiduel pré-activation modulé par FiLM (projection zero-init)."""

    def __init__(self, channels, cond_dim, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.film = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, cond):
        scale, shift = self.film(cond)[:, :, None, None].chunk(2, dim=1)
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(F.silu(h))
        return x + h


class PromptConditionedVAE(nn.Module):
    """VAE image <-> latent, conditionné par un vecteur de prompt déjà encodé."""

    def __init__(self, cond_dim=COND_DIM, base=64):
        super().__init__()
        # Encodeur : 32 -> 16 -> 8
        self.enc_in = nn.Conv2d(3, base, 3, padding=1)
        self.enc_block1 = ResFiLMBlock(base, cond_dim)
        self.enc_down1 = nn.Conv2d(base, base, 4, stride=2, padding=1)
        self.enc_block2 = ResFiLMBlock(base, cond_dim)
        self.enc_down2 = nn.Conv2d(base, base * 2, 4, stride=2, padding=1)
        self.enc_block3 = ResFiLMBlock(base * 2, cond_dim)
        self.enc_out = nn.Conv2d(base * 2, LATENT_CHANNELS * 2, 3, padding=1)
        # Décodeur : 8 -> 16 -> 32
        self.dec_in = nn.Conv2d(LATENT_CHANNELS, base * 2, 3, padding=1)
        self.dec_block1 = ResFiLMBlock(base * 2, cond_dim)
        self.dec_up1 = nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1)
        self.dec_block2 = ResFiLMBlock(base, cond_dim)
        self.dec_up2 = nn.ConvTranspose2d(base, base, 4, stride=2, padding=1)
        self.dec_block3 = ResFiLMBlock(base, cond_dim)
        self.dec_out = nn.Conv2d(base, 3, 3, padding=1)

    def encode(self, x, cond):
        h = self.enc_in(x)
        h = self.enc_block1(h, cond)
        h = self.enc_down1(h)
        h = self.enc_block2(h, cond)
        h = self.enc_down2(h)
        h = self.enc_block3(h, cond)
        mu, logvar = self.enc_out(h).chunk(2, dim=1)
        return mu, logvar.clamp(-30, 20)

    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z, cond):
        h = self.dec_in(z)
        h = self.dec_block1(h, cond)
        h = self.dec_up1(h)
        h = self.dec_block2(h, cond)
        h = self.dec_up2(h)
        h = self.dec_block3(h, cond)
        return torch.tanh(self.dec_out(F.silu(h)))


class DriftNetwork(nn.Module):
    """Champ de vitesse v(z, t, cond) pour le flow matching latent."""

    def __init__(self, cond_dim=COND_DIM, width=128, depth=4):
        super().__init__()
        self.time_emb = TimeEmbedding(cond_dim)
        self.in_conv = nn.Conv2d(LATENT_CHANNELS, width, 3, padding=1)
        self.blocks = nn.ModuleList(
            [ResFiLMBlock(width, cond_dim) for _ in range(depth)])
        self.out_norm = nn.GroupNorm(8, width)
        self.out_conv = nn.Conv2d(width, LATENT_CHANNELS, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, z, t, cond):
        c = cond + self.time_emb(t)
        h = self.in_conv(z)
        for block in self.blocks:
            h = block(h, c)
        return self.out_conv(F.silu(self.out_norm(h)))


class ONNXImageGenerator(nn.Module):
    """Générateur exportable : encodeur de texte + RK4 déroulé + décodage.

    Entrées : latent_noise [N,4,8,8] et prompt_ids [N,64] (byte-level,
    voir encode_prompt). Le temps est dérivé de z pour que le batch reste
    réellement dynamique dans le graphe tracé.
    """

    def __init__(self, text_encoder, vae, drift, latent_mean, latent_std,
                 steps=ODE_STEPS):
        super().__init__()
        self.text_encoder = text_encoder
        self.vae = vae
        self.drift = drift
        self.steps = steps
        self.dt = 1.0 / steps
        self.register_buffer("latent_mean", latent_mean.view(1, -1, 1, 1).float())
        self.register_buffer("latent_std", latent_std.view(1, -1, 1, 1).float())

    def forward(self, z, prompt_ids):
        cond = self.text_encoder(prompt_ids)
        dt = self.dt
        for i in range(self.steps):
            t = torch.ones_like(z[:, 0, 0, 0]) * (i * dt)
            k1 = self.drift(z, t, cond)
            k2 = self.drift(z + k1 * (dt / 2), t + dt / 2, cond)
            k3 = self.drift(z + k2 * (dt / 2), t + dt / 2, cond)
            k4 = self.drift(z + k3 * dt, t + dt, cond)
            z = z + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        z = z * self.latent_std + self.latent_mean
        img = self.vae.decode(z, cond)
        return torch.clamp((img + 1) / 2.0, 0.0, 1.0)


# --- PERTES IMAGE ---
def vae_loss(vae, imgs, cond, beta=BETA_KL):
    mu, logvar = vae.encode(imgs, cond)
    z = vae.reparameterize(mu, logvar)
    recon = vae.decode(z, cond)
    recon_loss = F.mse_loss(recon, imgs)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl_loss, recon_loss, kl_loss


def flow_matching_loss(drift, z1, cond):
    """Rectified flow : interpolation linéaire bruit -> donnée, cible z1 - z0."""
    t = torch.rand(z1.size(0), device=z1.device)
    z0 = torch.randn_like(z1)
    t_ = t.view(-1, 1, 1, 1)
    zt = (1 - t_) * z0 + t_ * z1
    return F.mse_loss(drift(zt, t, cond), z1 - z0)


# --- OUTILS ---
class EMA:
    """Moyenne mobile exponentielle des poids (qualité d'échantillonnage)."""

    def __init__(self, model, decay=EMA_DECAY):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model):
        model.load_state_dict(self.shadow)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = {k: v.detach().clone() for k, v in sd.items()}


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_caption_bank():
    """Tenseur [10 classes, T templates, MAX_PROMPT_LEN] de captions tokenisées."""
    return torch.stack([
        torch.stack([encode_prompt(tpl.format(cls)) for tpl in CAPTION_TEMPLATES])
        for cls in CIFAR10_CLASSES
    ])


def captions_for(labels_cpu, bank):
    """Caption aléatoire (template au hasard) pour chaque label du batch."""
    tpl = torch.randint(0, bank.size(1), (labels_cpu.size(0),))
    return bank[labels_cpu, tpl]


@torch.no_grad()
def compute_latent_stats(vae, text_enc, loader, bank, n_batches=50):
    """Moyenne/écart-type par canal des latents, pour les ramener vers N(0,1)."""
    vae.eval()
    text_enc.eval()
    feats = []
    for i, (imgs, lbls) in enumerate(loader):
        if i >= n_batches:
            break
        cond = text_enc(bank[lbls, 0].to(DEVICE))
        mu, logvar = vae.encode(imgs.to(DEVICE), cond)
        feats.append(vae.reparameterize(mu, logvar).float().cpu())
    z = torch.cat(feats)
    return z.mean(dim=(0, 2, 3)), z.std(dim=(0, 2, 3)).clamp_min(1e-4)


# --- ENTRAÎNEMENT IMAGE ---
def train_image(vae_epochs=VAE_EPOCHS, drift_epochs=DRIFT_EPOCHS):
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = True
    print(f"Appareil : {DEVICE} | AMP : {USE_AMP}")

    text_enc = TextEncoder().to(DEVICE)
    vae = PromptConditionedVAE().to(DEVICE)
    drift = DriftNetwork().to(DEVICE)
    opt_vae = optim.AdamW(
        list(vae.parameters()) + list(text_enc.parameters()), lr=LR_VAE)
    opt_drift = optim.AdamW(drift.parameters(), lr=LR_DRIFT)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    bank = build_caption_bank()

    start_phase, start_epoch = 1, 0
    latent_mean, latent_std = None, None

    if os.path.exists(IMG_CKPT):
        print(f"Checkpoint trouvé ('{IMG_CKPT}'), restauration...")
        ckpt = torch.load(IMG_CKPT, map_location=DEVICE, weights_only=True)
        text_enc.load_state_dict(ckpt["text_enc_state"])
        vae.load_state_dict(ckpt["vae_state"])
        drift.load_state_dict(ckpt["drift_state"])
        opt_vae.load_state_dict(ckpt["opt_vae"])
        opt_drift.load_state_dict(ckpt["opt_drift"])
        latent_mean = ckpt.get("latent_mean")
        latent_std = ckpt.get("latent_std")
        start_phase, start_epoch = ckpt["phase"], ckpt["epoch"] + 1
        if start_phase == 1 and start_epoch >= vae_epochs:
            start_phase, start_epoch = 2, 0
        print(f"Reprise : phase {start_phase}, époque {start_epoch + 1}")

    ema = EMA(drift)
    if os.path.exists(IMG_CKPT):
        ema_state = torch.load(IMG_CKPT, map_location=DEVICE,
                               weights_only=True).get("ema_state")
        if ema_state is not None:
            ema.load_state_dict(ema_state)

    loader = DataLoader(
        datasets.CIFAR10(
            root="./data", train=True, download=True,
            transform=T.Compose([T.ToTensor(), T.Normalize(0.5, 0.5)]),
        ),
        batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
        persistent_workers=NUM_WORKERS > 0,
    )

    def save_checkpoint(phase, epoch):
        atomic_save({
            "phase": phase,
            "epoch": epoch,
            "text_enc_state": text_enc.state_dict(),
            "vae_state": vae.state_dict(),
            "drift_state": drift.state_dict(),
            "opt_vae": opt_vae.state_dict(),
            "opt_drift": opt_drift.state_dict(),
            "ema_state": ema.state_dict(),
            "latent_mean": latent_mean,
            "latent_std": latent_std,
        }, IMG_CKPT)

    # PHASE 1 : VAE + encodeur de texte, entraînés conjointement
    if start_phase == 1:
        print("\n--- PHASE 1 : VAE + encodeur de texte ---")
        for epoch in range(start_epoch, vae_epochs):
            vae.train()
            text_enc.train()
            pbar = tqdm(loader, desc=f"VAE {epoch + 1}/{vae_epochs}")
            for imgs, lbls in pbar:
                cap = captions_for(lbls, bank).to(DEVICE)
                imgs = imgs.to(DEVICE, non_blocking=True)
                with torch.amp.autocast(DEVICE, enabled=USE_AMP):
                    cond = text_enc(cap)
                    loss, recon_l, kl_l = vae_loss(vae, imgs, cond)
                opt_vae.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt_vae)
                nn.utils.clip_grad_norm_(
                    list(vae.parameters()) + list(text_enc.parameters()), GRAD_CLIP)
                scaler.step(opt_vae)
                scaler.update()
                pbar.set_postfix(recon=f"{recon_l.item():.4f}",
                                 kl=f"{kl_l.item():.3f}")
            save_checkpoint(phase=1, epoch=epoch)
        start_epoch = 0

    # Geler VAE et encodeur de texte
    for m in (vae, text_enc):
        m.eval()
        for p in m.parameters():
            p.requires_grad = False

    if latent_mean is None:
        print("\nCalcul des statistiques latentes...")
        latent_mean, latent_std = compute_latent_stats(vae, text_enc, loader, bank)
        print(f"  mean={latent_mean.tolist()}\n  std ={latent_std.tolist()}")
        save_checkpoint(phase=2, epoch=-1)
    mean_dev = latent_mean.view(1, -1, 1, 1).to(DEVICE)
    std_dev = latent_std.view(1, -1, 1, 1).to(DEVICE)

    # PHASE 2 : flow matching dans l'espace latent normalisé
    if start_phase == 2:
        print("\n--- PHASE 2 : Drift Network (flow matching) ---")
        for epoch in range(start_epoch, drift_epochs):
            drift.train()
            pbar = tqdm(loader, desc=f"Flow {epoch + 1}/{drift_epochs}")
            for imgs, lbls in pbar:
                cap = captions_for(lbls, bank).to(DEVICE)
                imgs = imgs.to(DEVICE, non_blocking=True)
                with torch.no_grad():
                    cond = text_enc(cap)
                    mu, logvar = vae.encode(imgs, cond)
                    z1 = (vae.reparameterize(mu, logvar) - mean_dev) / std_dev
                with torch.amp.autocast(DEVICE, enabled=USE_AMP):
                    loss = flow_matching_loss(drift, z1, cond)
                opt_drift.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt_drift)
                nn.utils.clip_grad_norm_(drift.parameters(), GRAD_CLIP)
                scaler.step(opt_drift)
                scaler.update()
                ema.update(drift)
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            save_checkpoint(phase=2, epoch=epoch)

    print("\nEntraînement image terminé.")
    export_onnx()
    demo_prompts = [f"une photo de {c}" for c in CIFAR10_CLASSES]
    generate_images(demo_prompts, n_per_prompt=8, out_path=SAMPLES_PATH)
    if IN_COLAB:
        print("Téléchargement des fichiers (grille, checkpoint, ONNX)...")
        files.download(SAMPLES_PATH)
        files.download(IMG_CKPT)
        files.download(ONNX_PATH)


def build_generator_from_checkpoint():
    if not os.path.exists(IMG_CKPT):
        raise SystemExit(
            f"'{IMG_CKPT}' introuvable : lancez d'abord `python main.py train-image`.")
    ckpt = torch.load(IMG_CKPT, map_location=DEVICE, weights_only=True)
    if ckpt.get("latent_mean") is None:
        raise SystemExit("Phase 1 incomplète : relancez `python main.py train-image`.")
    text_enc = TextEncoder().to(DEVICE)
    text_enc.load_state_dict(ckpt["text_enc_state"])
    vae = PromptConditionedVAE().to(DEVICE)
    vae.load_state_dict(ckpt["vae_state"])
    drift = DriftNetwork().to(DEVICE)
    drift.load_state_dict(ckpt.get("ema_state") or ckpt["drift_state"])
    gen = ONNXImageGenerator(text_enc, vae, drift,
                             ckpt["latent_mean"], ckpt["latent_std"]).to(DEVICE)
    return gen.eval()


def export_onnx():
    print("\n--- Exportation ONNX du générateur d'images ---")
    generator = build_generator_from_checkpoint()
    dummy_z = torch.randn(1, LATENT_CHANNELS, LATENT_HW, LATENT_HW, device=DEVICE)
    dummy_ids = encode_prompt("une photo de chat").unsqueeze(0).to(DEVICE)
    torch.onnx.export(
        generator, (dummy_z, dummy_ids), ONNX_PATH,
        export_params=True, opset_version=18, do_constant_folding=True,
        input_names=["latent_noise", "prompt_ids"],
        output_names=["generated_image"],
        dynamic_axes={
            "latent_noise": {0: "batch_size"},
            "prompt_ids": {0: "batch_size"},
            "generated_image": {0: "batch_size"},
        },
        dynamo=False,
    )
    print(f"Modèle ONNX sauvegardé : {ONNX_PATH}")

    # Vérification croisée PyTorch / onnxruntime, en batch > 1
    try:
        import numpy as np
        import onnxruntime as ort
        sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
        z_t = torch.randn(2, LATENT_CHANNELS, LATENT_HW, LATENT_HW)
        ids_t = torch.stack([encode_prompt("une photo de chat"),
                             encode_prompt("une photo de camion")])
        ort_out = sess.run(None, {"latent_noise": z_t.numpy(),
                                  "prompt_ids": ids_t.numpy()})[0]
        with torch.no_grad():
            ref = generator(z_t.to(DEVICE), ids_t.to(DEVICE)).cpu().numpy()
        print(f"Vérification ONNX (batch=2) : écart max = "
              f"{np.abs(ort_out - ref).max():.2e}")
    except ImportError:
        print("onnxruntime absent : vérification ONNX ignorée.")


def generate_images(prompts, n_per_prompt=8, out_path=SAMPLES_PATH):
    generator = build_generator_from_checkpoint()
    all_prompts = [p for p in prompts for _ in range(n_per_prompt)]
    ids = torch.stack([encode_prompt(p) for p in all_prompts]).to(DEVICE)
    with torch.no_grad():
        z = torch.randn(len(all_prompts), LATENT_CHANNELS, LATENT_HW, LATENT_HW,
                        device=DEVICE)
        imgs = generator(z, ids)
    vutils.save_image(imgs, out_path, nrow=n_per_prompt)
    print(f"Grille sauvegardée : {out_path} (une ligne par prompt)")

    grid = vutils.make_grid(imgs.cpu(), nrow=n_per_prompt)
    plt.figure(figsize=(8, max(2, len(prompts))))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis("off")
    plt.title(" | ".join(prompts[:5]) + ("..." if len(prompts) > 5 else ""))
    plt.tight_layout()
    plt.show()


# --- GÉNÉRATEUR DE CODE ---
class CausalSelfAttention(nn.Module):
    """Attention multi-têtes causale avec cache clé/valeur optionnel.

    - `past_kv` : (k, v) accumulés des positions précédentes ; concaténés aux
      k/v courants pour un décodage incrémental.
    - `use_cache` : renvoie le nouveau (k, v) à réutiliser à l'étape suivante.
    - `attn_mask` : masque booléen (True = participe) pour le passage complet
      d'entraînement (causal + masque de padding sur les clés).
    """

    def __init__(self, dim, heads, dropout=0.1):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, attn_mask=None, past_kv=None, use_cache=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        new_kv = (k, v) if use_cache else None
        p = self.dropout if self.training else 0.0
        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                                 dropout_p=p)
        else:
            # Décodage incrémental (T=1) : la requête voit toutes les clés du
            # cache, ce qui est causal par construction — aucun masque requis.
            is_causal = past_kv is None and T > 1
            out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal,
                                                 dropout_p=p)
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.proj(out), new_kv


class SwiGLU(nn.Module):
    """Feed-forward SwiGLU : silu(w1(x)) * w3(x) -> w2(...)."""

    def __init__(self, dim, hidden=None):
        super().__init__()
        hidden = hidden or int(dim * 8 / 3)
        hidden = ((hidden + 63) // 64) * 64
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class DecoderBlock(nn.Module):
    """Bloc décodeur pré-norm : attention causale + SwiGLU."""

    def __init__(self, dim, heads, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = SwiGLU(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, past_kv=None, use_cache=False):
        a, new_kv = self.attn(self.norm1(x), attn_mask, past_kv, use_cache)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, new_kv


class CodeGenerator(nn.Module):
    """Transformer décodeur byte-level : prompt -> code/binaire (autorégressif).

    Améliorations : SwiGLU, poids liés (tok <-> head), initialisation résiduelle
    mise à l'échelle. Compatible 100% avec ONNXCodeGenerator (cache KV).
    """

    def __init__(self, vocab=VOCAB_SIZE, dim=CODE_DIM, heads=CODE_HEADS,
                 layers=CODE_LAYERS, max_len=MAX_CODE_LEN, dropout=0.1):
        super().__init__()
        self.max_len = max_len
        self.tok = nn.Embedding(vocab, dim, padding_idx=PAD)
        self.pos = nn.Parameter(torch.empty(1, max_len, dim))
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [DecoderBlock(dim, heads, dropout=dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self._init_weights(layers)

    def _init_weights(self, layers):
        nn.init.normal_(self.tok.weight, std=0.02)
        with torch.no_grad():
            self.tok.weight[PAD].zero_()
        nn.init.normal_(self.pos, std=0.02)
        resid_std = 0.02 / math.sqrt(2 * layers)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.qkv.weight, std=0.02)
            nn.init.normal_(blk.attn.proj.weight, std=resid_std)
            nn.init.normal_(blk.ff.w1.weight, std=0.02)
            nn.init.normal_(blk.ff.w3.weight, std=0.02)
            nn.init.normal_(blk.ff.w2.weight, std=resid_std)

    def forward(self, ids, caches=None, use_cache=False):
        B, T = ids.shape
        past_len = 0 if caches is None else caches[0][0].size(2)
        positions = torch.arange(past_len, past_len + T, device=ids.device)
        h = self.emb_drop(self.tok(ids) + self.pos[:, positions])

        attn_mask = None
        if caches is None and T > 1:
            # Passage complet : causal ET masque de padding sur les clés
            # (comme src_key_padding_mask) — les requêtes de padding ne sont
            # pas masquées, ce qui évite des lignes entièrement masquées (NaN).
            causal = torch.tril(
                torch.ones(T, T, dtype=torch.bool, device=ids.device))
            key_ok = (ids != PAD)[:, None, None, :]      # (B,1,1,T)
            attn_mask = causal[None, None] & key_ok      # (B,1,T,T)

        new_caches = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            past = None if caches is None else caches[i]
            h, kv = block(h, attn_mask=attn_mask, past_kv=past,
                          use_cache=use_cache)
            if use_cache:
                new_caches.append(kv)

        logits = self.head(self.norm(h))
        return (logits, new_caches) if use_cache else logits


class CodePairDataset(Dataset):
    """JSONL {"prompt": ..., "code": ...} -> séquences [BOS] prompt [SEP] code [EOS].

    La perte (labels) ne couvre que la partie code : le modèle apprend à
    générer du code, pas à recopier les prompts.
    """

    def __init__(self, path, max_len=MAX_CODE_LEN):
        self.samples = []
        self.is_binary = False
        skipped = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if "bin_hex" in item:
                    self.is_binary = True
                    payload = [b + BYTE_OFFSET for b in bytes.fromhex(item["bin_hex"])]
                else:
                    payload = text_to_ids(item["code"])
                seq = ([BOS] + text_to_ids(item["prompt"]) + [SEP]
                       + payload + [EOS])[:max_len]
                if SEP not in seq or seq.index(SEP) >= len(seq) - 1:
                    skipped += 1
                    continue
                ids = torch.tensor(seq, dtype=torch.long)
                labels = torch.full((len(seq),), -100, dtype=torch.long)
                sep_pos = seq.index(SEP)
                labels[sep_pos + 1:] = ids[sep_pos + 1:]
                self.samples.append((ids, labels))
        if skipped:
            print(f"[!] {skipped} exemple(s) ignoré(s) (prompt trop long).")
        if not self.samples:
            raise SystemExit(f"Aucun exemple exploitable dans '{path}'.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def collate_code(batch):
    max_len = max(ids.size(0) for ids, _ in batch)
    ids_out = torch.full((len(batch), max_len), PAD, dtype=torch.long)
    lbl_out = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (ids, labels) in enumerate(batch):
        ids_out[i, : ids.size(0)] = ids
        lbl_out[i, : labels.size(0)] = labels
    return ids_out, lbl_out


def train_code(data_path=CODE_DATA, epochs=CODE_EPOCHS, batch_size=CODE_BATCH,
               lr=LR_CODE, ckpt_path=None, rl_epochs=0):
    torch.manual_seed(SEED)
    ckpt_target = ckpt_path or CODE_CKPT
    print(f"Appareil : {DEVICE}")
    dataset = CodePairDataset(data_path)
    print(f"{len(dataset)} paires (prompt, code) chargées depuis '{data_path}'.")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=collate_code)

    model = CodeGenerator().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CodeGenerator : {n_params / 1e6:.2f}M paramètres (dim={CODE_DIM}, layers={CODE_LAYERS}, ctx={MAX_CODE_LEN}).")
    start_epoch = 0
    best_loss = float("inf")
    opt = optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    warmup = max(1, epochs // 10)
    sched = optim.lr_scheduler.SequentialLR(
        opt,
        schedulers=[
            optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warmup),
            optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - warmup), eta_min=lr * 0.05),
        ],
        milestones=[warmup],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    if os.path.exists(ckpt_target):
        print(f"Checkpoint trouvé ('{ckpt_target}'), restauration...")
        ckpt = torch.load(ckpt_target, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        if "sched_state" in ckpt:
            sched.load_state_dict(ckpt["sched_state"])
        start_epoch = ckpt["epoch"] + 1
        best_loss = ckpt.get("best_loss", ckpt.get("loss", float("inf")))
    eval_every = max(1, epochs // 10)
    probe_cases = [
        ("m85: return constant 42", 0, 0, 42),
        ("m85: add two integers r0 + r1", 4, 5, 9),
        ("m85: subtract r1 from r0", 10, 3, 7),
        ("m85: multiply r0 by r1", 6, 7, 42),
    ]

    model.train()
    for epoch in range(start_epoch, epochs):
        total, count = 0.0, 0
        pbar = tqdm(loader, desc=f"Code {epoch + 1}/{epochs}")
        for ids, labels in pbar:
            ids, labels = ids.to(DEVICE), labels.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                logits = model(ids)
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, VOCAB_SIZE),
                    labels[:, 1:].reshape(-1), ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            count += 1
            pbar.set_postfix(loss=f"{total / count:.4f}", lr=f"{opt.param_groups[0]['lr']:.1e}")
        sched.step()
        avg_loss = total / max(1, count)
        is_best = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss
        ckpt_data = {"model_state": model.state_dict(),
                     "opt_state": opt.state_dict(),
                     "sched_state": sched.state_dict(),
                     "epoch": epoch,
                     "loss": avg_loss,
                     "best_loss": best_loss}
        atomic_save(ckpt_data, ckpt_target)
        if is_best:
            atomic_save(ckpt_data, ckpt_target.replace(".pth", "_best.pth"))

        if dataset.is_binary and ((epoch + 1) % eval_every == 0 or epoch + 1 == epochs):
            from cortexm85_emu import run_m85
            model.eval()
            passed = 0
            for p_txt, r0, r1, expected in probe_cases:
                raw = sample_binary(
                    model, p_txt, temperature=0.1, top_k=1,
                    append_ret=False, constrain_rv64=False,
                )
                res = run_m85(raw, r0=r0, r1=r1)
                if res.ok and res.exit_r0 == expected:
                    passed += 1
            model.train()
            print(f"[Proactive M85 Probe @ epoch {epoch + 1}] {passed}/{len(probe_cases)} passed (loss={avg_loss:.4f})")
            if avg_loss < 1e-4 and passed == len(probe_cases):
                print("Convergence proactive atteinte (loss < 1e-4 et 100% probe), arrêt anticipé.")
                break
    print(f"Entraînement code terminé, checkpoint : {ckpt_target}")
    if dataset.is_binary and rl_epochs > 0:
        print(f"\n--- Enchaînement RL GRPO ({rl_epochs} époques) ---")
        train_riscv_rl(data_path=data_path, epochs=rl_epochs, ckpt_path=ckpt_target)
    if IN_COLAB:
        files.download(ckpt_target)


def _resolve_code_ckpt(ckpt_path=None):
    """Résout le chemin du checkpoint code/RISC-V (priorité: explicite > CODE_CKPT > vast_outputs)."""
    if ckpt_path is not None:
        return ckpt_path
    if os.path.exists(CODE_CKPT):
        return CODE_CKPT
    vast_ckpt = os.path.join("vast_outputs", "code_checkpoint.pth")
    if os.path.exists(vast_ckpt):
        return vast_ckpt
    return CODE_CKPT


_RV64_INVALID_OP_IDS = [BYTE_OFFSET + b for b in range(256) if (b & 0x03) != 0x03]


def _apply_rv64_constraints(logits, byte_pos):
    """Masque les tokens non-RV64IM (PAD/BOS/SEP, opcodes non-32bit, EOS intra-mot)."""
    masked = logits.clone()
    masked[..., [PAD, BOS, SEP]] = float("-inf")
    if byte_pos % 4 == 0:
        masked[..., _RV64_INVALID_OP_IDS] = float("-inf")
    else:
        masked[..., EOS] = float("-inf")
    return masked


@torch.no_grad()
def _sample_ids(model, prompt, max_new=400, temperature=0.8, top_k=40,
                constrain_rv64=False, return_stats=False):
    """Décodage autorégressif avec cache KV : retourne les IDs générés (et stats optionnelles)."""
    model.eval()
    ids = [BOS] + text_to_ids(prompt)[: MAX_CODE_LEN // 2] + [SEP]
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    logits, caches = model(x, use_cache=True)
    generated = []
    stats = []
    for _ in range(max_new):
        if len(ids) + len(generated) >= model.max_len:
            break
        step = logits[:, -1] / max(temperature, 1e-5)      # (1, vocab)
        if constrain_rv64:
            step = _apply_rv64_constraints(step, len(generated))
        if top_k > 0:
            kth = torch.topk(step, min(top_k, step.size(-1))).values[..., -1:]
            step = step.masked_fill(step < kth, float("-inf"))
        probs = F.softmax(step, dim=-1)
        next_id = torch.multinomial(probs, 1)  # (1, 1)
        tok = next_id.item()
        if return_stats:
            valid = torch.isfinite(step[0])
            p_v = probs[0, valid]
            ent = float(-(p_v * p_v.clamp_min(1e-12).log()).sum().item())
            top_v, top_i = torch.topk(probs[0], min(3, probs.size(-1)))
            top_alts = [
                (int(ti) - BYTE_OFFSET if int(ti) >= BYTE_OFFSET else None, float(tv))
                for tv, ti in zip(top_v.tolist(), top_i.tolist()) if tv > 0.0
            ]
            stats.append({
                "pos": len(generated),
                "token_id": tok,
                "byte": tok - BYTE_OFFSET if tok >= BYTE_OFFSET else None,
                "prob": float(probs[0, tok].item()),
                "entropy": ent,
                "top_alts": top_alts,
            })
        if tok == EOS:
            break
        generated.append(tok)
        logits, caches = model(next_id, caches=caches, use_cache=True)
    return (generated, stats) if return_stats else generated


@torch.no_grad()
def sample_code(model, prompt, max_new=400, temperature=0.8, top_k=40):
    """Décodage autorégressif texte avec cache KV."""
    return ids_to_text(_sample_ids(model, prompt, max_new=max_new,
                                     temperature=temperature, top_k=top_k))


@torch.no_grad()
def sample_binary_with_stats(model, prompt, max_new=512, temperature=0.2,
                             top_k=20, append_ret=True, constrain_rv64=True):
    """Décodage RV64IM avec statistiques par token (probabilité, entropie)."""
    align = 4 if constrain_rv64 else 2
    max_new = max_new - (max_new % align)
    gen, stats = _sample_ids(model, prompt, max_new=max_new,
                             temperature=temperature, top_k=top_k,
                             constrain_rv64=constrain_rv64, return_stats=True)
    raw = bytes(b - BYTE_OFFSET for b in gen if b >= BYTE_OFFSET)
    aligned_len = len(raw) - (len(raw) % align)
    raw = raw[:aligned_len]
    byte_stats = [s for s in stats if s["byte"] is not None][:aligned_len]
    if append_ret and constrain_rv64 and (len(raw) < 4 or raw[-4:] != b"\x67\x80\x00\x00"):
        raw = raw + b"\x67\x80\x00\x00"
    return raw, byte_stats


@torch.no_grad()
def sample_binary(model, prompt, max_new=512, temperature=0.2, top_k=20,
                  append_ret=True, constrain_rv64=True):
    """Décodage autorégressif d'octets bruts (instructions 32-bit RV64)."""
    raw, _ = sample_binary_with_stats(
        model, prompt, max_new=max_new, temperature=temperature,
        top_k=top_k, append_ret=append_ret, constrain_rv64=constrain_rv64,
    )
    return raw


def generate_code(prompt, temperature=0.8, top_k=40, ckpt_path=None):
    ckpt = _resolve_code_ckpt(ckpt_path)
    if not os.path.exists(ckpt):
        raise SystemExit(
            f"'{ckpt}' introuvable : lancez d'abord `python main.py train-code`.")
    model = CodeGenerator().to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                     weights_only=True)["model_state"])
    code = sample_code(model, prompt, temperature=temperature, top_k=top_k)
    print(f"# Prompt : {prompt}\n{'-' * 60}\n{code}")
    return code


def generate_riscv(prompt, a0=0, a1=0, temperature=0.2, top_k=20,
                   run_emu=True, backend="auto", max_retries=4, ckpt_path=None,
                   best_of=1):
    """Émet des mots 32-bit RV64IM bruts avec vérification/retry proactif et sélection best-of-N."""
    from riscv_emu import disassemble_rv64, run_rv64

    ckpt = _resolve_code_ckpt(ckpt_path)
    if not os.path.exists(ckpt):
        raise SystemExit(
            f"'{ckpt}' introuvable : lancez d'abord `python main.py train-code --data data/riscv_binary_pairs.jsonl`.")
    model = CodeGenerator().to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                     weights_only=True)["model_state"])

    attempts = max(1, max_retries if run_emu else 1, best_of if run_emu else 1)
    best_raw, best_res = b"", None
    valid_candidates = []
    for attempt in range(attempts):
        cur_k = 1 if attempt == 1 and top_k != 1 else top_k
        cur_temp = min(0.8, temperature + 0.15 * max(0, attempt - 1))
        raw = sample_binary(model, prompt, temperature=cur_temp, top_k=cur_k)
        best_raw = raw
        if not run_emu or not raw:
            break
        res = run_rv64(raw, a0=a0, a1=a1, backend=backend)
        best_res = res
        if res.ok and res.mcause is None:
            valid_candidates.append((res.cycles, len(raw), raw, res))
            if attempt > 0 and len(valid_candidates) == 1:
                print(f"# [Proactive retry #{attempt}] OK")
            if len(valid_candidates) >= max(1, best_of):
                break
        else:
            print(f"# [Proactive retry {attempt + 1}/{attempts}] emu failed (mcause={res.mcause}, err={res.error!r})")

    if valid_candidates:
        valid_candidates.sort(key=lambda item: (item[0], item[1]))
        _, _, best_raw, best_res = valid_candidates[0]

    print(f"# Prompt : {prompt}\n# Bytes ({len(best_raw)}): {best_raw.hex()}")
    print(disassemble_rv64(best_raw))
    if run_emu and best_raw and best_res is not None:
        print(f"# Emulator ({best_res.backend}): ok={best_res.ok} a0={best_res.exit_a0} "
              f"cycles={best_res.cycles} mcause={best_res.mcause} error={best_res.error!r}")
    return best_raw


def introspect_riscv(prompt, a0=0, a1=0, temperature=0.2, top_k=20,
                     backend="auto", ckpt_path=None, trace=True, trace_limit=32):
    """Introspection complète : confiance/entropie par mot, désassemblage et trace RV64IM."""
    from riscv_emu import disassemble_rv64, run_rv64

    model = _load_code_model(ckpt_path=ckpt_path)
    raw, byte_stats = sample_binary_with_stats(
        model, prompt, temperature=temperature, top_k=top_k,
    )
    mean_prob = sum(s["prob"] for s in byte_stats) / max(1, len(byte_stats))
    mean_ent = sum(s["entropy"] for s in byte_stats) / max(1, len(byte_stats))
    max_ent = max((s["entropy"] for s in byte_stats), default=0.0)

    print(f"# Introspection : {prompt}")
    print(f"# Bytes ({len(raw)}): {raw.hex()}")
    print(f"# Model confidence: mean_prob={mean_prob:.3f} | mean_entropy={mean_ent:.3f} | max_entropy={max_ent:.3f}")
    for off in range(0, len(byte_stats), 4):
        chunk = byte_stats[off : off + 4]
        word_hex = raw[off : off + 4].hex()
        w_prob = sum(c["prob"] for c in chunk) / len(chunk)
        w_ent = sum(c["entropy"] for c in chunk) / len(chunk)
        print(f"  insn@{0x80100000 + off:08x}: {word_hex} | avg_prob={w_prob:.3f} | avg_ent={w_ent:.3f}")
        if w_ent > 0.25:
            hi = max(chunk, key=lambda c: c["entropy"])
            alts = ", ".join(
                f"{'EOS' if b is None else f'0x{b:02x}'}({p:.2f})"
                for b, p in hi.get("top_alts", [])
            )
            if alts:
                print(f"    -> uncertain byte+{hi['pos'] % 4} alts: {alts}")

    print(disassemble_rv64(raw))
    res = run_rv64(raw, a0=a0, a1=a1, backend=backend, trace=trace, trace_limit=trace_limit)
    print(f"# Emulator ({res.backend}): ok={res.ok} a0={res.exit_a0} cycles={res.cycles} mcause={res.mcause}")
    if res.opcode_hist:
        print(f"# Opcode histogram: {res.opcode_hist}")
    if trace and res.trace:
        print(f"# Execution trace (first {len(res.trace)} steps):")
        for row in res.trace:
            print(f"  c={row['cycle']:02d} pc=0x{row['pc']:08x} {row['op']:<9s} "
                  f"insn=0x{row['insn']:08x} x{row['rd']:02d}={row['rd_val']} a0={row['a0']} a1={row['a1']}")
    return {
        "prompt": prompt,
        "raw": raw,
        "token_stats": byte_stats,
        "mean_prob": mean_prob,
        "mean_entropy": mean_ent,
        "exec": res,
    }


def _rollout_rv64(model, ref_model, prompt, max_new, temperature, emu, vec_expects):
    """Exécute un rollout autorégressif contraint RV64IM et l'évalue sur l'émulateur."""
    prefix = [BOS] + text_to_ids(prompt)[: MAX_CODE_LEN // 2] + [SEP]
    cur = torch.tensor([prefix], dtype=torch.long, device=DEVICE)
    caches = None
    ref_caches = None
    log_probs, kl_terms, gen_tokens = [], [], []
    temp = max(temperature, 1e-4)

    for _ in range(max_new):
        inp = cur if caches is None else cur[:, -1:]
        logits, caches = model(inp, caches=caches, use_cache=True)
        with torch.no_grad():
            ref_logits, ref_caches = ref_model(inp, caches=ref_caches, use_cache=True)
        next_logits = _apply_rv64_constraints(logits[0, -1] / temp, len(gen_tokens))
        ref_step = _apply_rv64_constraints(ref_logits[0, -1] / temp, len(gen_tokens))
        dist = torch.distributions.Categorical(logits=next_logits)
        valid_idx = torch.isfinite(next_logits).nonzero(as_tuple=True)[0]
        cur_lp_v = F.log_softmax(next_logits[valid_idx], dim=-1)
        ref_lp_v = F.log_softmax(ref_step[valid_idx], dim=-1)
        kl = (cur_lp_v.exp() * (cur_lp_v - ref_lp_v)).sum()

        tok = dist.sample()
        log_probs.append(dist.log_prob(tok))
        kl_terms.append(kl)
        tok_id = tok.item()
        if tok_id == EOS:
            break
        gen_tokens.append(tok_id)
        cur = torch.cat([cur, tok.view(1, 1)], dim=1)
        if cur.size(1) >= MAX_CODE_LEN:
            break

    raw = bytes(b - BYTE_OFFSET for b in gen_tokens if b >= BYTE_OFFSET)
    raw = raw[: len(raw) - (len(raw) % 4)]
    non_empty = len(raw) >= 4
    if len(raw) < 4 or raw[-4:] != b"\x67\x80\x00\x00":
        raw = raw + b"\x67\x80\x00\x00"

    passed, trapped, total_cycles = 0, False, 0
    for ta0, ta1, exp_a0 in vec_expects:
        res = emu.run(raw, a0=ta0, a1=ta1)
        if not res.ok or res.mcause is not None:
            trapped = True
            break
        total_cycles += res.cycles
        if res.exit_a0 == exp_a0:
            passed += 1

    is_exact = False
    if not non_empty or trapped:
        reward = -0.5
    else:
        frac = passed / len(vec_expects)
        reward = 0.2 + 0.8 * frac
        if passed == len(vec_expects):
            is_exact = True
            if (total_cycles / len(vec_expects)) <= 200:
                reward += 0.05

    lp_sum = torch.stack(log_probs).sum() if log_probs else None
    kl_mean = torch.stack(kl_terms).mean() if kl_terms else None
    return lp_sum, kl_mean, reward, is_exact


def train_riscv_rl(data_path="data/riscv_binary_pairs.jsonl", epochs=5,
                   lr=1e-5, max_new=64, max_items=32, temperature=0.35,
                   ckpt_path=None, group_size=4, kl_coef=0.1):
    """Apprentissage par renforcement GRPO (group-relative + ancre KL) guidé par RV64Emulator."""
    import copy
    from riscv_emu import RV64Emulator

    torch.manual_seed(SEED)
    ckpt_target = _resolve_code_ckpt(ckpt_path)
    emu = RV64Emulator(max_steps=50_000)
    test_vectors = [(7, 3), (0, 0), (1, 1), (10, 4), (48, 18), (-5, 3)]
    tasks = []
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "bin_hex" not in row:
                continue
            ref_raw = bytes.fromhex(row["bin_hex"])
            vec_expects = []
            for ta0, ta1 in test_vectors:
                ref_res = emu.run(ref_raw, a0=ta0, a1=ta1)
                if ref_res.ok and ref_res.mcause is None:
                    vec_expects.append((ta0, ta1, ref_res.exit_a0))
            if vec_expects:
                tasks.append((row["prompt"], vec_expects))
    if not tasks:
        raise SystemExit(f"Aucune paire bin_hex exécutable trouvée dans '{data_path}'.")

    model = CodeGenerator().to(DEVICE)
    if os.path.exists(ckpt_target):
        ckpt = torch.load(ckpt_target, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        print(f"RL (GRPO) : checkpoint chargé depuis '{ckpt_target}' ({len(tasks)} tâches).")

    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    baseline = 0.0
    max_new = max(4, max_new - (max_new % 4))
    group_size = max(1, group_size)
    probe_tasks = tasks[: min(16, len(tasks))]

    def _eval_greedy():
        model.eval()
        ok = 0
        for p_txt, vec_expects in probe_tasks:
            raw_g = sample_binary(model, p_txt, max_new=max_new, temperature=0.1, top_k=1)
            all_ok = True
            for ta0, ta1, exp_a0 in vec_expects:
                r_g = emu.run(raw_g, a0=ta0, a1=ta1)
                if not (r_g.ok and r_g.mcause is None and r_g.exit_a0 == exp_a0):
                    all_ok = False
                    break
            if all_ok:
                ok += 1
        return ok

    init_greedy = _eval_greedy() if os.path.exists(ckpt_target) else 0
    best_exact = -1
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(tasks)).tolist()[:max_items]
        rewards, exacts = [], 0
        for idx in perm:
            prompt, vec_expects = tasks[idx]
            group = [
                _rollout_rv64(model, ref_model, prompt, max_new, temperature, emu, vec_expects)
                for _ in range(group_size)
            ]
            g_rewards = [r for _, _, r, _ in group]
            g_mean = sum(g_rewards) / len(g_rewards)
            g_var = sum((r - g_mean) ** 2 for r in g_rewards) / len(g_rewards)
            g_std = g_var ** 0.5

            losses = []
            for lp_sum, kl_mean, r, is_exact in group:
                rewards.append(r)
                if is_exact:
                    exacts += 1
                if lp_sum is not None:
                    adv = (r - g_mean) / (g_std + 1e-4) if (group_size > 1 and g_std > 1e-6) else (r - baseline)
                    losses.append(-(lp_sum * adv) + kl_coef * kl_mean)

            if losses:
                loss = torch.stack(losses).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                opt.step()
            baseline = 0.9 * baseline + 0.1 * g_mean

        avg_r = sum(rewards) / max(1, len(rewards))
        print(f"RL Epoch {epoch + 1}/{epochs} | reward={avg_r:.3f} | exact={exacts}/{len(rewards)}")
        if exacts >= best_exact:
            best_exact = exacts
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    final_greedy = _eval_greedy()
    if os.path.exists(ckpt_target) and final_greedy < init_greedy:
        print(f"RL garde-fou : greedy {final_greedy}/{len(probe_tasks)} < initial {init_greedy}/{len(probe_tasks)}, conservation du checkpoint initial.")
        return ckpt_target

    atomic_save({"model_state": best_state, "epoch": epochs, "rl": True}, ckpt_target)
    print(f"RL terminé, meilleur checkpoint sauvegardé ({best_exact} exact, greedy {final_greedy}/{len(probe_tasks)}) : {ckpt_target}")
    return ckpt_target


# --- EXPORT ONNX DU GÉNÉRATEUR DE CODE (avec cache KV) ---
class ONNXCodeGenerator(nn.Module):
    """Graphe ONNX d'un PAS de décodage avec cache clé/valeur.

    Réutilise les poids d'un CodeGenerator entraîné mais recalcule l'attention
    explicitement (matmul + softmax) — plus robuste à l'export que SDPA avec
    cache dynamique. Un seul graphe gère l'amorçage (past de longueur 0) et les
    pas incrémentaux (T=1), grâce à des entrées explicites :

      input_ids     (B, T)              tokens à encoder
      position_ids  (B, T)              positions absolues correspondantes
      attn_mask     (B, 1, T, T+P)      masque additif (0 = visible, -1e9 sinon)
      past_k_i/v_i  (B, H, P, Dh)       cache par couche (P peut valoir 0)

    Sorties : logits (B, T, vocab) et present_k_i/v_i (B, H, P+T, Dh).
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.n_layers = len(model.blocks)
        self.heads = model.blocks[0].attn.heads
        self.head_dim = model.blocks[0].attn.head_dim
        self.scale = self.head_dim ** -0.5

    def forward(self, input_ids, position_ids, attn_mask, *pasts):
        m = self.model
        B, T = input_ids.shape
        C = self.heads * self.head_dim
        h = m.tok(input_ids) + m.pos[0][position_ids]      # (B, T, C)

        presents = []
        for i, blk in enumerate(m.blocks):
            x = blk.norm1(h)
            q, k, v = blk.attn.qkv(x).split(C, dim=2)
            q = q.view(B, T, self.heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.heads, self.head_dim).transpose(1, 2)
            pk, pv = pasts[2 * i], pasts[2 * i + 1]
            k = torch.cat([pk, k], dim=2)                  # (B, H, P+T, Dh)
            v = torch.cat([pv, v], dim=2)
            presents += [k, v]
            scores = (q @ k.transpose(-2, -1)) * self.scale   # (B, H, T, P+T)
            scores = scores + attn_mask
            a = torch.softmax(scores, dim=-1) @ v          # (B, H, T, Dh)
            a = a.transpose(1, 2).reshape(B, T, C)
            h = h + blk.attn.proj(a)
            h = h + blk.ff(blk.norm2(h))

        logits = m.head(m.norm(h))
        return (logits, *presents)


def _causal_add_mask(seq, total):
    """Masque additif causal (seq requêtes x total clés). La clé j est visible
    par la requête i si j <= (total - seq) + i (préfixe déjà en cache inclus)."""
    import numpy as np
    past = total - seq
    qi = np.arange(seq)[:, None] + past
    kj = np.arange(total)[None, :]
    m = np.where(kj <= qi, 0.0, NEG_INF).astype(np.float32)
    return m[None, None]                                   # (1, 1, seq, total)


def _load_code_model(ckpt_path=None):
    ckpt = _resolve_code_ckpt(ckpt_path)
    if not os.path.exists(ckpt):
        raise SystemExit(
            f"'{ckpt}' introuvable : lancez d'abord `python main.py train-code`.")
    model = CodeGenerator().to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                     weights_only=True)["model_state"])
    return model.eval()


def _code_io_names(n_layers):
    ins = ["input_ids", "position_ids", "attn_mask"]
    outs = ["logits"]
    for i in range(n_layers):
        ins += [f"past_k_{i}", f"past_v_{i}"]
        outs += [f"present_k_{i}", f"present_v_{i}"]
    return ins, outs


def export_code_onnx(ckpt_path=None):
    print("\n--- Exportation ONNX du générateur de code (cache KV) ---")
    model = _load_code_model(ckpt_path=ckpt_path)
    wrapper = ONNXCodeGenerator(model).to(DEVICE).eval()
    H, Dh, L = wrapper.heads, wrapper.head_dim, wrapper.n_layers

    # Trace avec un past NON vide (P=3) et T=1 : la concaténation du cache est
    # ainsi présente dans le graphe ; les axes dynamiques couvrent P=0 et T>1.
    P, T = 3, 1
    dummy_ids = torch.zeros(1, T, dtype=torch.long, device=DEVICE)
    dummy_pos = torch.full((1, T), P, dtype=torch.long, device=DEVICE)
    dummy_mask = torch.zeros(1, 1, T, P + T, device=DEVICE)
    dummy_past = [torch.zeros(1, H, P, Dh, device=DEVICE) for _ in range(2 * L)]

    in_names, out_names = _code_io_names(L)
    dyn = {"input_ids": {0: "batch", 1: "seq"},
           "position_ids": {0: "batch", 1: "seq"},
           "attn_mask": {0: "batch", 2: "seq", 3: "total"},
           "logits": {0: "batch", 1: "seq"}}
    for i in range(L):
        dyn[f"past_k_{i}"] = {0: "batch", 2: "past"}
        dyn[f"past_v_{i}"] = {0: "batch", 2: "past"}
        dyn[f"present_k_{i}"] = {0: "batch", 2: "total"}
        dyn[f"present_v_{i}"] = {0: "batch", 2: "total"}

    torch.onnx.export(
        wrapper, (dummy_ids, dummy_pos, dummy_mask, *dummy_past), ONNX_CODE_PATH,
        export_params=True, opset_version=18, do_constant_folding=True,
        input_names=in_names, output_names=out_names, dynamic_axes=dyn,
        dynamo=False,
    )
    print(f"Modèle ONNX sauvegardé : {ONNX_CODE_PATH}")

    # Vérification : décodage greedy ONNX vs PyTorch (cache KV) sur un prompt.
    try:
        toks_pt = _greedy_torch(model, "écris une fonction", 30)
        toks_ox = _greedy_onnx(ONNX_CODE_PATH, L, H, Dh, "écris une fonction", 30)
        match = toks_pt == toks_ox
        print(f"Vérification ONNX vs PyTorch (greedy, {len(toks_pt)} tokens) : "
              f"{'identiques ✓' if match else 'DIFFÉRENTS ✗'}")
    except ImportError:
        print("onnxruntime absent : vérification ONNX ignorée.")


@torch.no_grad()
def _greedy_torch(model, prompt, n):
    ids = [BOS] + text_to_ids(prompt)[: MAX_CODE_LEN // 2] + [SEP]
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    logits, caches = model(x, use_cache=True)
    out = []
    for _ in range(n):
        nxt = int(logits[:, -1].argmax())
        if nxt == EOS:
            break
        out.append(nxt)
        logits, caches = model(torch.tensor([[nxt]], device=DEVICE),
                               caches=caches, use_cache=True)
    return out


def _greedy_onnx(path, n_layers, heads, head_dim, prompt, n, session=None):
    import numpy as np
    import onnxruntime as ort
    sess = session or ort.InferenceSession(
        path, providers=["CPUExecutionProvider"])
    _, out_names = _code_io_names(n_layers)

    ids = [BOS] + text_to_ids(prompt)[: MAX_CODE_LEN // 2] + [SEP]
    lp = len(ids)
    past = [np.zeros((1, heads, 0, head_dim), np.float32)
            for _ in range(2 * n_layers)]

    def step(token_ids, start_pos):
        t = len(token_ids)
        total = past[0].shape[2] + t
        feed = {"input_ids": np.array([token_ids], np.int64),
                "position_ids": np.array([list(range(start_pos, start_pos + t))],
                                         np.int64),
                "attn_mask": _causal_add_mask(t, total)}
        for i in range(n_layers):
            feed[f"past_k_{i}"] = past[2 * i]
            feed[f"past_v_{i}"] = past[2 * i + 1]
        res = dict(zip(out_names, sess.run(None, feed)))
        for i in range(n_layers):
            past[2 * i] = res[f"present_k_{i}"]
            past[2 * i + 1] = res[f"present_v_{i}"]
        return res["logits"]

    logits = step(ids, 0)                                  # amorçage
    out = []
    for _ in range(n):
        nxt = int(logits[0, -1].argmax())
        if nxt == EOS:
            break
        out.append(nxt)
        logits = step([nxt], lp + len(out) - 1)            # pas incrémental
    return out


def generate_code_onnx(prompt, max_new=400, temperature=0.8, top_k=40,
                       seed=None):
    """Génère du code via le graphe ONNX + cache KV, sous onnxruntime."""
    import numpy as np
    import onnxruntime as ort
    if not os.path.exists(ONNX_CODE_PATH):
        raise SystemExit(f"'{ONNX_CODE_PATH}' introuvable : lancez d'abord "
                         f"`python main.py export-code-onnx`.")
    sess = ort.InferenceSession(ONNX_CODE_PATH,
                                providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    # nombre de couches déduit des sorties du graphe
    n_layers = sum(1 for o in sess.get_outputs() if o.name.startswith("present_k_"))
    heads = sess.get_outputs()[1].shape[1]
    head_dim = sess.get_outputs()[1].shape[3]
    _, out_names = _code_io_names(n_layers)

    ids = [BOS] + text_to_ids(prompt)[: MAX_CODE_LEN // 2] + [SEP]
    lp = len(ids)
    past = [np.zeros((1, heads, 0, head_dim), np.float32)
            for _ in range(2 * n_layers)]

    def step(token_ids, start_pos):
        t = len(token_ids)
        total = past[0].shape[2] + t
        feed = {"input_ids": np.array([token_ids], np.int64),
                "position_ids": np.array([list(range(start_pos, start_pos + t))],
                                         np.int64),
                "attn_mask": _causal_add_mask(t, total)}
        for i in range(n_layers):
            feed[f"past_k_{i}"] = past[2 * i]
            feed[f"past_v_{i}"] = past[2 * i + 1]
        res = dict(zip(out_names, sess.run(None, feed)))
        for i in range(n_layers):
            past[2 * i] = res[f"present_k_{i}"]
            past[2 * i + 1] = res[f"present_v_{i}"]
        return res["logits"][0, -1]

    logits = step(ids, 0)
    generated = []
    for _ in range(max_new):
        if lp + len(generated) >= MAX_CODE_LEN:
            break
        step_logits = logits / max(temperature, 1e-5)
        if top_k > 0:
            kth = np.partition(step_logits, -top_k)[-top_k]
            step_logits = np.where(step_logits < kth, -np.inf, step_logits)
        probs = np.exp(step_logits - step_logits.max())
        probs /= probs.sum()
        nxt = int(rng.choice(len(probs), p=probs))
        if nxt == EOS:
            break
        generated.append(nxt)
        logits = step([nxt], lp + len(generated) - 1)
    code = ids_to_text(generated)
    print(f"# Prompt : {prompt}  (ONNX + cache KV)\n{'-' * 60}\n{code}")
    return code


# --- CLI ---
def main():
    parser = argparse.ArgumentParser(
        description="wwebtvmedia : génération d'images et de code par prompt.")
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("train-image", help="Entraîne VAE + flow matching (CIFAR-10)")
    p.add_argument("--vae-epochs", type=int, default=VAE_EPOCHS)
    p.add_argument("--drift-epochs", type=int, default=DRIFT_EPOCHS)

    p = sub.add_parser("train-code", help="Entraîne le générateur de code")
    p.add_argument("--data", default=CODE_DATA)
    p.add_argument("--epochs", type=int, default=CODE_EPOCHS)
    p.add_argument("--batch-size", type=int, default=CODE_BATCH)
    p.add_argument("--lr", type=float, default=LR_CODE)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--rl-epochs", type=int, default=0,
                   help="Époques RL GRPO optionnelles après l'entraînement SFT")

    p = sub.add_parser("generate-image", help="Génère des images depuis un prompt")
    p.add_argument("--prompt", action="append", required=True,
                   help="Répétable pour plusieurs prompts")
    p.add_argument("--n", type=int, default=8, help="Images par prompt")
    p.add_argument("--out", default=SAMPLES_PATH)

    p = sub.add_parser("generate-code", help="Génère du code depuis un prompt")
    p.add_argument("--prompt", required=True)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--ckpt", default=None)

    p = sub.add_parser("generate-riscv",
                       help="Émet des instructions RV64 32-bit brutes et les teste")
    p.add_argument("--prompt", required=True)
    p.add_argument("--a0", type=int, default=0)
    p.add_argument("--a1", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--backend", choices=["auto", "python", "qemu"], default="auto")
    p.add_argument("--retries", type=int, default=4,
                   help="Tentatives proactives si l'émulateur échoue")
    p.add_argument("--no-emu", action="store_true")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--best-of", type=int, default=1,
                   help="Nombre de candidats valides à comparer (cycles/taille)")

    p = sub.add_parser("inspect-riscv",
                       help="Introspection modèle (entropie/confiance) + trace d'exécution RV64")
    p.add_argument("--prompt", required=True)
    p.add_argument("--a0", type=int, default=0)
    p.add_argument("--a1", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--backend", choices=["auto", "python", "qemu"], default="auto")
    p.add_argument("--trace-limit", type=int, default=32)
    p.add_argument("--no-trace", action="store_true")
    p.add_argument("--ckpt", default=None)

    p = sub.add_parser("rl-riscv",
                       help="Fine-tuning par renforcement (GRPO + émulateur RV64)")
    p.add_argument("--data", default="data/riscv_binary_pairs.jsonl")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--max-items", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--kl-coef", type=float, default=0.1)
    p.add_argument("--ckpt", default=None)

    sub.add_parser("export-onnx", help="Exporte le générateur d'images en ONNX")
    p = sub.add_parser("export-code-onnx",
                       help="Exporte le générateur de code en ONNX (cache KV)")
    p.add_argument("--ckpt", default=None)

    p = sub.add_parser("generate-code-onnx",
                       help="Génère du code via le graphe ONNX + cache KV")
    p.add_argument("--prompt", required=True)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=None)

    args = parser.parse_args()
    if args.cmd == "train-image":
        train_image(args.vae_epochs, args.drift_epochs)
    elif args.cmd == "train-code":
        train_code(args.data, args.epochs, args.batch_size, args.lr,
                   ckpt_path=args.ckpt, rl_epochs=args.rl_epochs)
    elif args.cmd == "generate-image":
        generate_images(args.prompt, n_per_prompt=args.n, out_path=args.out)
    elif args.cmd == "generate-code":
        generate_code(args.prompt, args.temperature, args.top_k, ckpt_path=args.ckpt)
    elif args.cmd == "generate-riscv":
        generate_riscv(args.prompt, a0=args.a0, a1=args.a1,
                       temperature=args.temperature, top_k=args.top_k,
                       run_emu=not args.no_emu, backend=args.backend,
                       max_retries=args.retries, ckpt_path=args.ckpt,
                       best_of=args.best_of)
    elif args.cmd == "inspect-riscv":
        introspect_riscv(args.prompt, a0=args.a0, a1=args.a1,
                         temperature=args.temperature, top_k=args.top_k,
                         backend=args.backend, ckpt_path=args.ckpt,
                         trace=not args.no_trace, trace_limit=args.trace_limit)
    elif args.cmd == "rl-riscv":
        train_riscv_rl(data_path=args.data, epochs=args.epochs, lr=args.lr,
                       max_new=args.max_new, max_items=args.max_items,
                       temperature=args.temperature, ckpt_path=args.ckpt,
                       group_size=args.group_size, kl_coef=args.kl_coef)
    elif args.cmd == "export-onnx":
        export_onnx()
    elif args.cmd == "export-code-onnx":
        export_code_onnx(ckpt_path=args.ckpt)
    elif args.cmd == "generate-code-onnx":
        generate_code_onnx(args.prompt, temperature=args.temperature,
                           top_k=args.top_k, seed=args.seed)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
