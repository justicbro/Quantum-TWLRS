from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    csv_path = Path("experiments/rank_sweep_gpu/rank_sweep_results.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"未找到结果文件: {csv_path}")

    out_dir = csv_path.parent
    df = pd.read_csv(csv_path)
    df = df.sort_values(["method", "rank"])

    metrics = [
        ("psnr", "PSNR (dB)"),
        ("ssim", "SSIM"),
        ("rse_full", "RSE (Full)"),
        ("rse_missing", "RSE (Missing)"),
        ("time_sec", "Time (s)"),
    ]

    for metric, ylabel in metrics:
        plt.figure(figsize=(7, 5))
        for method, sub in df.groupby("method"):
            plt.plot(sub["rank"], sub[metric], marker="o", linewidth=2, label=method)
        plt.xlabel("Rank (r, used as [r,r,r])")
        plt.ylabel(ylabel)
        plt.title(f"{ylabel} vs Rank")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        save_path = out_dir / f"rank_sweep_{metric}.png"
        plt.savefig(save_path, dpi=160)
        plt.close()
        print(f"saved: {save_path}")

    # Optional 2x2 overview (most important four)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    overview = [("psnr", "PSNR (dB)"), ("ssim", "SSIM"), ("rse_missing", "RSE (Missing)"), ("time_sec", "Time (s)")]
    axes = axes.ravel()
    for ax, (metric, ylabel) in zip(axes, overview):
        for method, sub in df.groupby("method"):
            ax.plot(sub["rank"], sub[metric], marker="o", linewidth=2, label=method)
        ax.set_xlabel("Rank")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(True, alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    overview_path = out_dir / "rank_sweep_overview_2x2.png"
    fig.savefig(overview_path, dpi=160)
    plt.close(fig)
    print(f"saved: {overview_path}")


if __name__ == "__main__":
    main()
