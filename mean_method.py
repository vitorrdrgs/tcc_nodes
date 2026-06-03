import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# ==========================================
# 1. PARÂMETROS GLOBAIS
# ==========================================
eps = 0.5
timescale = 1.0 / eps
threshold = eps
nPts = 10000
tMaxSim = 100 * timescale
numHarmonics = 15

cores = {
    "Real": "0.3",          # GrayLevel[0.3]
    "Avg": "red",
    "Hybrid": "#8e44ad",
    "PurePade": "#2ecc71",
    "Tubo": "#3498db"
}

# ==========================================
# 2. DEFINIÇÃO DA FÍSICA
# ==========================================
def fOrig(t, y):
    y1, y2 = y
    term1 = 1 - (y1 * np.cos(t) + y2 * np.sin(t))**2
    term2 = -y1 * np.sin(t) + y2 * np.cos(t)
    dy1 = -eps * np.sin(t) * term1 * term2
    dy2 = eps * np.cos(t) * term1 * term2
    return np.array([dy1, dy2])

def fAvg(y):
    y1, y2 = y
    term = 1 - (y1**2 + y2**2) / 4.0
    dy1 = (eps / 2.0) * y1 * term
    dy2 = (eps / 2.0) * y2 * term
    return np.array([dy1, dy2])

# Wrapper fAvg para solve_ivp (que exige t, y)
def fAvg_ivp(t, y):
    return fAvg(y)

def trans(t, y):
    return y[0] * np.cos(t) + y[1] * np.sin(t)

ci = np.array([0.8, 0.0])

# ==========================================
# 3. INTEGRAÇÃO GROUND TRUTH
# ==========================================
print("Integrando Ground Truth e Averaging...")
solReal = solve_ivp(fOrig, [0, tMaxSim], ci, dense_output=True, rtol=1e-8, atol=1e-8)
solPura = solve_ivp(fAvg_ivp, [0, tMaxSim], ci, dense_output=True, rtol=1e-8, atol=1e-8)

# ==========================================
# 4. DATASETS E VALIDAÇÃO
# ==========================================
print("Gerando datasets...")
tSamples = np.linspace(0.1, tMaxSim, nPts)
yReal_samples = solReal.sol(tSamples).T  # Shape: (nPts, 2)

# Resíduos: fOrig(t, y) - fAvg(y)
resid_samples = np.array([fOrig(t, y) - fAvg(y) for t, y in zip(tSamples, yReal_samples)])
# Pure flow: fOrig(t, y)
pure_samples = np.array([fOrig(t, y) for t, y in zip(tSamples, yReal_samples)])

# Conversão para tensores PyTorch
t_tensor = torch.tensor(tSamples, dtype=torch.float32).view(-1, 1)
y_tensor = torch.tensor(yReal_samples, dtype=torch.float32)
resid_tensor = torch.tensor(resid_samples, dtype=torch.float32)
pure_tensor = torch.tensor(pure_samples, dtype=torch.float32)

# Embaralhar e dividir 80/20
indices = torch.randperm(nPts)
train_idx, val_idx = indices[:int(0.8*nPts)], indices[int(0.8*nPts):]

# Datasets Hybrid (t -> resid)
t_train, t_val = t_tensor[train_idx], t_tensor[val_idx]
res_train, res_val = resid_tensor[train_idx], resid_tensor[val_idx]

# Datasets Pure Pade (y -> fOrig)
y_train, y_val = y_tensor[train_idx], y_tensor[val_idx]
pur_train, pur_val = pure_tensor[train_idx], pure_tensor[val_idx]

# ==========================================
# 5. ARQUITETURAS NEURAIS
# ==========================================
class HybridNet(nn.Module):
    def __init__(self, num_harmonics=15):
        super().__init__()
        self.w = nn.Linear(1, num_harmonics)
        self.amp = nn.Linear(num_harmonics, 2)
        self.den = nn.Sequential(
            nn.Linear(1, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )
        
    def forward(self, t):
        num = self.amp(torch.sin(self.w(t)))
        den = torch.abs(self.den(t)) + 1.0
        return num / den

class PurePadeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.P = nn.Sequential(
            nn.Linear(2, 30),
            nn.Tanh(),
            nn.Linear(30, 2)
        )
        self.Q = nn.Sequential(
            nn.Linear(2, 20),
            nn.Tanh(),
            nn.Linear(20, 1)
        )
        
    def forward(self, y):
        num = self.P(y)
        den = torch.abs(self.Q(y)) + 1.0
        return num / den

hybrid_net = HybridNet(numHarmonics)
pure_pade_net = PurePadeNet()

# ==========================================
# 6. TREINAMENTO
# ==========================================
def train_model(model, x_train, y_train, epochs=1000, lr=0.01):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(x_train)
        loss = criterion(output, y_train)
        loss.backward()
        optimizer.step()
        if (epoch+1) % 200 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item():.6f}")

print("Treinando HybridNet...")
train_model(hybrid_net, t_train, res_train, epochs=800)

print("Treinando PurePadeNet...")
train_model(pure_pade_net, y_train, pur_train, epochs=800)

# Wrappers Numéricos Protegidos
def corrH(t):
    with torch.no_grad():
        t_t = torch.tensor([[t]], dtype=torch.float32)
        return hybrid_net(t_t).numpy().flatten()

def fieldPP(y):
    with torch.no_grad():
        y_t = torch.tensor([y], dtype=torch.float32)
        return pure_pade_net(y_t).numpy().flatten()

# ==========================================
# 7. INTEGRAÇÃO DOS FLUXOS APRENDIDOS
# ==========================================
print("Integrando Fluxos Neurais...")

def fHyb(t, y):
    return fAvg(y) + corrH(t)

def fPP(t, y):
    return fieldPP(y)

solHyb = solve_ivp(fHyb, [0, tMaxSim], ci, dense_output=True, rtol=1e-5, atol=1e-5)
solPP = solve_ivp(fPP, [0, tMaxSim], ci, dense_output=True, rtol=1e-5, atol=1e-5)

# ==========================================
# 8. FUNÇÕES ESCALARES E NORMAS
# ==========================================
t_eval = np.linspace(0, tMaxSim, 3000)

xReal_eval = trans(t_eval, solReal.sol(t_eval))
xAvg_eval = trans(t_eval, solPura.sol(t_eval))
xHyb_eval = trans(t_eval, solHyb.sol(t_eval))
xPP_eval = trans(t_eval, solPP.sol(t_eval))

nAvg = np.abs(xReal_eval - xAvg_eval)
nHyb = np.abs(xReal_eval - xHyb_eval)
nPP = np.abs(xReal_eval - xPP_eval)

# Escapes
def get_escape_time(norm_array, t_array):
    escapes = t_array[norm_array > threshold]
    return escapes[0] if len(escapes) > 0 else tMaxSim

tEvAvg = get_escape_time(nAvg, t_eval)
tEvHyb = get_escape_time(nHyb, t_eval)
tEvPP = get_escape_time(nPP, t_eval)

# ==========================================
# 9 & 10 & 11. PLOTAGEM
# ==========================================
plt.style.use('seaborn-v0_8-whitegrid')
fig = plt.figure(figsize=(12, 20))

# --- Plot 1: Coleta Baldillou ---
ax1 = plt.subplot(4, 1, 1)
t_coleta = np.linspace(0, timescale, 500)
ax1.plot(t_coleta, trans(t_coleta, solReal.sol(t_coleta)), color=cores["Real"], label="Real")
ax1.plot(t_coleta, trans(t_coleta, solPura.sol(t_coleta)), color=cores["Avg"], linestyle="--", label="Averaging")
mask = tSamples <= timescale
ax1.scatter(tSamples[mask], trans(tSamples[mask], solReal.sol(tSamples[mask])), color='red', s=5, zorder=5)
ax1.set_title("Baldillou Collection Process (Treino em 1/ε)", fontweight='bold')
ax1.legend()

# --- Plot 2: Métricas ---
ax2 = plt.subplot(4, 1, 2)
ax2.plot(t_eval, nAvg, color='red', lw=1, label="Erro Averaging (Taylor)")
ax2.plot(t_eval, nHyb, color=cores["Hybrid"], lw=1.5, label="Erro Baldillou (Padé-Rational)")
ax2.plot(t_eval, nPP, color=cores["PurePade"], lw=1.5, label="Erro Pure Padé Flow")
ax2.fill_between(t_eval, nAvg, nHyb, color='purple', alpha=0.1)
ax2.axvline(timescale, color='gray', linestyle='--')
ax2.axhline(threshold, color='gray', linestyle='--')
ax2.set_ylim(0, 5)
ax2.set_title("Métricas de Erro: Taylor vs Hybrid vs Pure Padé Flow", fontweight='bold')
ax2.legend(loc='upper left')

# --- Plot 3: Trajetória Hybrid ---
def plot_trajectory(ax, x_approx, tEv, title, color):
    tEnd = max(timescale * 2, tEv * 1.1)
    t_plot = np.linspace(0, tEnd, 1000)
    
    x_real_p = trans(t_plot, solReal.sol(t_plot))
    x_approx_p = np.interp(t_plot, t_eval, x_approx)
    
    ax.plot(t_plot, x_real_p, color=cores["Real"], lw=1, label="Real")
    ax.plot(t_plot, x_approx_p, color=color, lw=1.5, label="Aproximação")
    ax.fill_between(t_plot, x_real_p - threshold, x_real_p + threshold, color=cores["Tubo"], alpha=0.15)
    
    ax.axvline(timescale, color='gray', linestyle='--')
    ax.axvline(tEv, color='red', lw=2)
    ax.text(tEv, -2.4, f"VALIDADE t = {tEv:.2f}", color='red', bbox=dict(facecolor='white', alpha=0.8), fontweight='bold')
    ax.set_ylim(-2.8, 2.8)
    ax.set_title(title, fontweight='bold')
    ax.legend(loc='upper right')

ax3 = plt.subplot(4, 1, 3)
plot_trajectory(ax3, xHyb_eval, tEvHyb, "Baldillou Hybrid (Padé-Rational NODE)", cores["Hybrid"])

# --- Plot 4: Espaço de Fase ---
ax4 = plt.subplot(4, 1, 4)
t_phase = np.linspace(tMaxSim - 30, tMaxSim, 1000)

def calc_v(sol_func, t_arr):
    y = sol_func.sol(t_arr)
    return -y[0] * np.sin(t_arr) + y[1] * np.cos(t_arr)

vReal = calc_v(solReal, t_phase)
vAvg = calc_v(solPura, t_phase)
vHyb = calc_v(solHyb, t_phase)

ax4.plot(trans(t_phase, solReal.sol(t_phase)), vReal, color='gray', lw=1, label="Real")
ax4.plot(trans(t_phase, solPura.sol(t_phase)), vAvg, color='red', linestyle='--', lw=1.5, label="Averaging Puro")
ax4.plot(trans(t_phase, solHyb.sol(t_phase)), vHyb, color=cores["Hybrid"], lw=1.5, label="Hybrid Padé-NODE")

circ_bg = Circle((0, 0), 2, color='blue', alpha=0.05)
circ_border = Circle((0, 0), 2, color='blue', fill=False, alpha=0.2)
ax4.add_patch(circ_bg)
ax4.add_patch(circ_border)

ax4.set_xlim(-2.6, 2.6)
ax4.set_ylim(-2.6, 2.6)
ax4.set_aspect('equal')
ax4.set_title("Espaço de Fase (R²): Ciclo Limite Final", fontweight='bold')
ax4.set_xlabel("Posição x")
ax4.set_ylabel("Velocidade v")
ax4.legend(loc='upper right')

plt.tight_layout()
plt.show()