"""Render result figures as dependency-free SVG (renders on GitHub, doubles as the social preview).

Reads results/*.json and writes figures/*.svg. No matplotlib: the charts are emitted as plain SVG so the repo
reproduces them with the standard library alone.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

INK = "#1f2933"
MUTED = "#8a94a6"
GRID = "#e4e7eb"
BLUE = "#2563eb"
AMBER = "#d97706"
TEAL = "#0d9488"
ROSE = "#e11d48"


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def bar_chart(path, title, subtitle, groups, series, ymax=0.8, note=""):
    """groups: list of group labels (x). series: list of (label, color, [ (value, lo, hi) per group ])."""
    W, H = 900, 470
    L, R, T, B = 70, 30, 96, 96
    pw, ph = W - L - R, H - T - B
    n_g, n_s = len(groups), len(series)
    gw = pw / n_g
    bw = gw * 0.72 / n_s
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="-apple-system,Segoe UI,Roboto,sans-serif">']
    s.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    s.append(f'<text x="{L}" y="34" font-size="22" font-weight="700" fill="{INK}">{esc(title)}</text>')
    s.append(f'<text x="{L}" y="58" font-size="14" fill="{MUTED}">{esc(subtitle)}</text>')
    # y grid + labels
    ticks = 5
    for i in range(ticks + 1):
        v = ymax * i / ticks
        y = T + ph - ph * (v / ymax)
        s.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W-R}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{L-10}" y="{y+4:.1f}" font-size="12" fill="{MUTED}" text-anchor="end">{v:.1f}</text>')
    # bars
    for gi, g in enumerate(groups):
        gx = L + gw * gi
        for li, line in enumerate(str(g).split("\n")):
            s.append(f'<text x="{gx+gw/2:.1f}" y="{T+ph+24+li*16}" font-size="13" fill="{INK}" text-anchor="middle">{esc(line)}</text>')
        for si, (lab, color, vals) in enumerate(series):
            v, lo, hi = vals[gi]
            if v is None:
                continue
            x = gx + gw * 0.14 + bw * si
            bh = ph * (v / ymax)
            y = T + ph - bh
            s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            label_y = y - 6
            if lo is not None and hi is not None:
                yl, yh = T + ph - ph * (lo / ymax), T + ph - ph * (hi / ymax)
                cx = x + bw / 2
                s.append(f'<line x1="{cx:.1f}" y1="{yl:.1f}" x2="{cx:.1f}" y2="{yh:.1f}" stroke="{INK}" stroke-width="1.3"/>')
                s.append(f'<line x1="{cx-3:.1f}" y1="{yh:.1f}" x2="{cx+3:.1f}" y2="{yh:.1f}" stroke="{INK}" stroke-width="1.3"/>')
                s.append(f'<line x1="{cx-3:.1f}" y1="{yl:.1f}" x2="{cx+3:.1f}" y2="{yl:.1f}" stroke="{INK}" stroke-width="1.3"/>')
                label_y = yh - 6
            s.append(f'<text x="{x+bw/2:.1f}" y="{label_y:.1f}" font-size="11" fill="{INK}" text-anchor="middle">{v:.2f}</text>')
    # legend
    lx = L
    ly = H - 30
    for lab, color, _ in series:
        s.append(f'<rect x="{lx}" y="{ly-11}" width="13" height="13" fill="{color}" rx="2"/>')
        s.append(f'<text x="{lx+19}" y="{ly}" font-size="13" fill="{INK}">{esc(lab)}</text>')
        lx += 24 + len(lab) * 7.6
    if note:
        s.append(f'<text x="{W-R}" y="{H-12}" font-size="11" fill="{MUTED}" text-anchor="end">{esc(note)}</text>')
    s.append("</svg>")
    Path(path).write_text("\n".join(s))
    print("wrote", path)


def g(d, *keys):
    for k in keys:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


def mf(d):
    if d is None:
        return (None, None, None)
    return (d.get("macro_f1"), d["ci95"][0] if "ci95" in d else None, d["ci95"][1] if "ci95" in d else None)


def main():
    tfidf = load("tfidf.json")
    bge = load("bge_m3.json")
    llm = load("llm_zero_shot.json")
    xlmr = load("xlmr_lora.json")

    # Figure 1: the headline romanised gap (TF-IDF, native-script training vs + romanised augmentation)
    no_rom = g(tfidf, "without_theekshana_only")
    with_rom = g(tfidf, "all_train+romanised")
    bar_chart(
        FIG / "headline_romanised_gap.svg",
        "Romanised Singlish is the hard part",
        "Character TF-IDF + logistic regression, macro-F1 with 95% bootstrap CI",
        ["Sinhala news\n(native script)", "Same comments in\nSinglish (romanised)"],
        [("Trained on native script only", ROSE, [mf(g(no_rom, "news")), mf(g(no_rom, "news_romanised"))]),
         ("+ romanised training copies", TEAL, [mf(g(with_rom, "news")), mf(g(with_rom, "news_romanised"))])],
        ymax=0.8,
        note="3 open datasets, deduplicated, leak-free splits",
    )

    # Figure 2: model comparison across the three test slices
    series = [("Char TF-IDF + LR", BLUE,
               [mf(g(with_rom, "news")), mf(g(with_rom, "codemixed")), mf(g(with_rom, "news_romanised"))]),
              ("bge-m3 + LR", AMBER,
               [mf(g(bge, "test", "news")), mf(g(bge, "test", "codemixed")), mf(g(bge, "test", "news_romanised"))])]
    if llm:
        best = "few_shot" if "few_shot" in llm else "zero_shot"
        series.append((f"Qwen2.5-7B ({best.replace('_', '-')})", TEAL,
                       [mf(g(llm, best, "news")), mf(g(llm, best, "codemixed")), mf(g(llm, best, "news_romanised"))]))
    if xlmr:
        series.append(("XLM-R-large LoRA", ROSE,
                       [mf(g(xlmr, "test", "news")), mf(g(xlmr, "test", "codemixed")), mf(g(xlmr, "test", "news_romanised"))]))
    bar_chart(
        FIG / "model_comparison.svg",
        "Three test slices, four approaches",
        "Macro-F1 with 95% bootstrap CI on held-out test sets",
        ["Sinhala news", "Code-mixed\n(real Singlish)", "News romanised\n(synthetic Singlish)"],
        series,
        ymax=0.8,
        note="LLM scored on 200 sampled comments per slice",
    )


if __name__ == "__main__":
    main()
