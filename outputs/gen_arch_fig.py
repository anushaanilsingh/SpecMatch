import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(11, 4.8), dpi=300)
ax.axis('off')

# Style definitions
box_style_data = dict(boxstyle='round,pad=0.5', facecolor='#e3f2fd', edgecolor='#1976d2', linewidth=1.5)
box_style_ret = dict(boxstyle='round,pad=0.5', facecolor='#e8f5e9', edgecolor='#388e3c', linewidth=1.5)
box_style_con = dict(boxstyle='round,pad=0.5', facecolor='#fff3e0', edgecolor='#f57c00', linewidth=1.5)
box_style_rerank = dict(boxstyle='round,pad=0.5', facecolor='#f3e5f5', edgecolor='#7b1fa2', linewidth=1.5)
box_style_eval = dict(boxstyle='round,pad=0.5', facecolor='#fce4ec', edgecolor='#c2185b', linewidth=1.5)

# Stage 1: Input & Data
ax.text(0.08, 0.78, 'Query Input\n(e.g., "black 5 drawer\ndresser by Guilford")', ha='center', va='center', bbox=box_style_data, fontsize=8.5, fontweight='bold')
ax.text(0.08, 0.22, 'Product Catalog\n(42,994 Products:\nFeatures, Name, Desc)', ha='center', va='center', bbox=box_style_data, fontsize=8.5, fontweight='bold')

# Stage 2: Retrieval Baselines
ax.text(0.32, 0.22, 'Candidate Retrieval\n• BM25Okapi (Lexical)\n• all-MiniLM-L6-v2 (Dense)\n• Hybrid RRF (k=60)', ha='center', va='center', bbox=box_style_ret, fontsize=8.5, fontweight='bold')

# Stage 3: Constraint Extraction & Matching
ax.text(0.32, 0.78, 'Rule-Based Extractor\n• Color, Material, Size\n• Dimension, Count, Brand\n(119 Constrained Queries)', ha='center', va='center', bbox=box_style_con, fontsize=8.5, fontweight='bold')
ax.text(0.58, 0.78, 'Three-State Matcher\n• SATISFIED\n• VIOLATED\n• UNKNOWN (Neutral)', ha='center', va='center', bbox=box_style_con, fontsize=8.5, fontweight='bold')

# Stage 4: Candidate Pool
ax.text(0.58, 0.22, 'Candidate Pool (Top-10)\n[Candidate Membership\nPreserved]', ha='center', va='center', bbox=box_style_ret, fontsize=8.5, fontweight='bold')

# Stage 5: Soft Reranker
rerank_formula = (
    "Soft Exponential Reranker\n"
    r"$S_{\mathrm{rerank}} = S_{\mathrm{base}} \cdot e^{\lambda \Delta}$" + "\n"
    r"$\Delta = \frac{0.10 N_{\mathrm{SAT}} - 0.35 N_{\mathrm{VIO}}}{|\mathcal{K}_q|}$" + "\n"
    r"$\lambda = 1.0$ (Default)"
)
ax.text(0.81, 0.50, rerank_formula, ha='center', va='center', bbox=box_style_rerank, fontsize=8.5, fontweight='bold')

# Stage 6: Dual-Track Evaluation
ax.text(0.96, 0.50, 'Dual-Track\nEvaluation\n\nTrack A: IR\nTrack B: CSR', ha='center', va='center', bbox=box_style_eval, fontsize=8, fontweight='bold')

# Connecting Arrows
arrow_kw = dict(arrowstyle='->', lw=1.5, color='#37474f')
ax.annotate('', xy=(0.20, 0.22), xytext=(0.16, 0.22), arrowprops=arrow_kw)
ax.annotate('', xy=(0.20, 0.78), xytext=(0.16, 0.78), arrowprops=arrow_kw)
ax.annotate('', xy=(0.46, 0.78), xytext=(0.43, 0.78), arrowprops=arrow_kw)
ax.annotate('', xy=(0.46, 0.22), xytext=(0.43, 0.22), arrowprops=arrow_kw)
ax.annotate('', xy=(0.58, 0.65), xytext=(0.58, 0.35), arrowprops=dict(arrowstyle='<->', lw=1.2, color='#78909c', linestyle='dashed'))
ax.annotate('', xy=(0.70, 0.52), xytext=(0.67, 0.28), arrowprops=arrow_kw)
ax.annotate('', xy=(0.70, 0.48), xytext=(0.67, 0.72), arrowprops=arrow_kw)
ax.annotate('', xy=(0.91, 0.50), xytext=(0.89, 0.50), arrowprops=arrow_kw)

plt.title('SpecMatch System Architecture: Decoupled Candidate Retrieval, Three-State Constraint Matching, and Soft Reranking', fontsize=11, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig('SpecMatch/report/figures/00_system_architecture.png', dpi=300)
plt.savefig('SpecMatch/research/figures/00_system_architecture.png', dpi=300)
plt.close()
print('Generated 00_system_architecture.png successfully!')
