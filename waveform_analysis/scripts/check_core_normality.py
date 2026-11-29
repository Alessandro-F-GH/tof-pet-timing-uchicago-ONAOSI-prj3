"""Quick Gaussian-shape diagnostics on the fixed LED Tukey core."""
import argparse
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from waveform_analysis.scripts.analyze_energy_timing_correlation import (
    paired_board, tukey, write_csv,
)
from waveform_analysis.data.results import resolve_run_config
from waveform_analysis.reporting.stats import metric_values


def describe(x, fit_cfg, seed):
    mu, sigma = np.mean(x), np.std(x, ddof=1)
    if not sigma > 0:
        raise ValueError("Constant residual distribution")
    z = (x-mu)/sigma
    ad = stats.anderson(x, dist="norm")
    normal = stats.normaltest(x)
    ctr = metric_values(x, fit_cfg, seed=seed)["ctr_ps"]
    return dict(n=len(x), mean_ps=float(mu), sigma_ps=float(sigma),
                ctr_ps=float(ctr), gaussian_fwhm_ps=float(2.354820045*sigma),
                ctr_over_gaussian_fwhm=float(ctr/(2.354820045*sigma)),
                skewness=float(stats.skew(x, bias=False)),
                excess_kurtosis=float(stats.kurtosis(x, fisher=True, bias=False)),
                anderson_darling=float(ad.statistic),
                ad_reference_critical_5pct=float(ad.critical_values[
                    np.argmin(np.abs(ad.significance_level-5))]),
                normaltest_statistic=float(normal.statistic),
                normaltest_nominal_p=float(normal.pvalue),
                fraction_abs_z_gt_2=float(np.mean(np.abs(z)>2)),
                fraction_abs_z_gt_3=float(np.mean(np.abs(z)>3)))


def run(args):
    out=args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    fig, axes=plt.subplots(2,2,figsize=(11,8), constrained_layout=True)
    qq, qaxes=plt.subplots(2,2,figsize=(11,8), constrained_layout=True)
    comparison, caxes=plt.subplots(1,2,figsize=(11,4.5), constrained_layout=True)
    rows=[]
    for i,board in enumerate(("UC","FBK")):
        paths=[getattr(args,board.lower()+"_"+c+"_run") for c in ("energy","timing")]
        data=paired_board(*paths)
        _,flags=tukey(data["led"],args.iqr_multiplier)
        core=~flags.any(axis=1)
        if core.sum()<20:
            raise ValueError("Too few core events")
        for j,(channel,path) in enumerate(zip(("energy","timing"),paths)):
            cfg=resolve_run_config(path)["fit"]
            ax,qa=axes[i,j],qaxes[i,j]
            # Standardized plots compare distribution shapes, independently of width.
            grid=np.linspace(-5,5,401)
            ax.plot(grid,stats.norm.pdf(grid),"k--",label="Standard normal")
            qa.plot([-5,5],[-5,5],"k--",label="Normal reference")
            for key,label,color in (("led","LED","tab:blue"),("ml","ML Wide","tab:orange")):
                x=data[key][core,j]
                d=describe(x,cfg,args.seed)
                rows.append(dict(board=board,channel=channel,method=label,
                    matched=data["matched"],excluded=int((~core).sum()),**d))
                z=(x-d["mean_ps"])/d["sigma_ps"]
                ax.hist(z,bins=np.linspace(-5,5,101),weights=np.full(len(z),10/len(z)),
                        histtype="step",color=color,label=label)
                # Plot empirical quantiles, including tails, without drawing every event.
                p=np.unique(np.r_[np.geomspace(.5/len(z),.05,150),
                              np.linspace(.05,.95,401),
                              1-np.geomspace(.5/len(z),.05,150)])
                qa.plot(stats.norm.ppf(p),np.quantile(z,p),color=color,label=label)
                if channel=="timing":
                    ca=caxes[0 if key=="led" else 1]
                    ca.hist(z,bins=np.linspace(-5,5,101),weights=np.full(len(z),10/len(z)),
                            histtype="step",label=board)
                print(f"{board} {channel} {label} | N={len(x)} | "
                      f"sigma={d['sigma_ps']:.3f} | CTR={d['ctr_ps']:.3f} | "
                      f"CTR/(2.355 sigma)={d['ctr_over_gaussian_fwhm']:.4f} | "
                      f"skew={d['skewness']:.4f} | excess kurtosis={d['excess_kurtosis']:.4f} | "
                      f"AD={d['anderson_darling']:.3f}",flush=True)
            ax.set(title=f"{board} {channel}",xlabel="Standardized residual",ylabel="Density",xlim=(-5,5))
            qa.set(title=f"{board} {channel}",xlabel="Normal quantile",ylabel="Empirical quantile")
            ax.legend(); qa.legend()
            ax.grid(alpha=.2); qa.grid(alpha=.2)
    for ca,label in zip(caxes,("LED","ML Wide")):
        ca.plot(grid,stats.norm.pdf(grid),"k--",label="Standard normal")
        ca.set(title=f"Timing {label}",xlabel="Standardized residual",ylabel="Density",xlim=(-5,5))
        ca.legend(); ca.grid(alpha=.2)
    write_csv(out/"core_normality.csv",rows)
    for f,name in ((fig,"core_distributions"),(qq,"core_qq_plots"),
                   (comparison,"standardized_timing_comparison")):
        f.savefig(out/(name+".pdf"))
        f.savefig(out/(name+".png"),dpi=170)
        plt.close(f)
    print("NOTE: normality p-values and AD critical values are nominal references only. "
          "The core is selected using paired LED Tukey fences; standard normality null "
          "calibration does not account for that selection. Inspect effect sizes and Q-Q plots.",
          flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for board in ("uc","fbk"):
        for channel in ("energy","timing"):
            p.add_argument(f"--{board}-{channel}-run",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--iqr-multiplier",type=float,default=3)
    p.add_argument("--seed",type=int,default=42)
    run(p.parse_args())


if __name__=="__main__":
    main()
