"""Residual distributions: central and outer regions with a common LED-energy interval.

No training. Waveform example is optional and reads only existing prepared caches.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from waveform_analysis.analysis.residual_statistics.analyze_energy_timing_correlation import (
    paired_board, tukey, write_csv, variance_contribution,
)
from waveform_analysis.data.results import resolve_run_config, read_run_manifest
from waveform_analysis.reporting.stats import metric_values


def rmse(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2))) if len(x) else None


def describe(x, fit_cfg, seed):
    sigma = float(np.std(x, ddof=1))
    ad = stats.anderson(x, dist="norm")
    ctr = metric_values(x, fit_cfg, seed=seed)["ctr_ps"]
    return dict(n=len(x), mean_ps=float(np.mean(x)), sigma_ps=sigma,
                ctr_ps=float(ctr), rmse_ps=rmse(x),
                gaussian_fwhm_ps=2.354820045*sigma,
                ctr_over_gaussian_fwhm=float(ctr/(2.354820045*sigma)),
                anderson_darling=float(ad.statistic),
                ad_reference_critical_5pct=float(ad.critical_values[
                    np.argmin(np.abs(ad.significance_level-5))]))


def save(fig, out, name):
    fig.savefig(out/(name+".pdf"), dpi=200)
    fig.savefig(out/(name+".png"), dpi=200)
    plt.close(fig)


def background_estimate(data, fences, flags, gate_ps, offsets):
    """Uniform common-delay approximation: count only shared LED outliers.

    Residuals are centered by channel-specific LED calibration. Under the
    diagonal approximation a common uncentered delay u gives r_j=u-offset_j.
    The accepted u interval is [-gate,gate], assuming the gate is on raw LED
    difference. Use shifted fences to compute the common tail length.
    """
    lo = np.asarray(fences["low_ps"]) + offsets
    hi = np.asarray(fences["high_ps"]) + offsets
    # BOTH outside their own fences: complement of the union of intervals.
    edges = sorted(set([-gate_ps, gate_ps] + [
        float(np.clip(v,-gate_ps,gate_ps)) for v in np.r_[lo,hi]]))
    width = 0.
    core_width = 0.
    for a,b in zip(edges,edges[1:]):
        mid=(a+b)/2
        inside=(mid>=lo)&(mid<=hi)
        if not inside.any():
            width+=b-a
        if inside.all():
            core_width+=b-a
    if width<=0:
        raise ValueError("Shared tail has zero available width")
    shared = flags.all(axis=1)
    n_shared=int(shared.sum())
    density=n_shared/width
    return dict(gate_half_width_ps=gate_ps, shared_tail_width_ps=width,
                joint_core_width_ps=core_width, shared_count=n_shared,
                assumed_offsets_ps=list(map(float,offsets)),
                estimated_random_total=density*2*gate_ps,
                estimated_random_fraction=density*2*gate_ps/data["matched"],
                estimated_random_in_core=density*core_width,
                estimated_random_core_fraction=density*core_width/int((~flags.any(axis=1)).sum()))


def waveform_example(board, paths, data, flags, args, out):
    from waveform_analysis.data.prepared_cache import PreparedCacheLookup
    from waveform_analysis.data.view import model_sample_mask, model_target
    lookup=PreparedCacheLookup()
    shared=np.flatnonzero(flags.all(axis=1))
    if not len(shared):
        print(f"{board}: no shared outlier for waveform example",flush=True)
        return
    # Pick objectively the largest minimum absolute LED residual across channels.
    event_row=shared[np.argmax(np.min(np.abs(data["led"][shared]),axis=1))]
    event_id=int(data["event_id"][event_row])
    core_ids=data["event_id"][~flags.any(axis=1)]
    fig,axes=plt.subplots(2,2,figsize=(11,6),constrained_layout=True)
    for j,(family,path) in enumerate(zip(("energy","timing"),paths)):
        cfg=resolve_run_config(path)
        if args.cache_root is not None:
            cfg["preprocessing"]["cache_dir"]=str(args.cache_root.resolve()/"preprocessing")
        ds=lookup.find("blind",cfg,read_run_manifest(path))
        ids=np.asarray(ds.event_index)
        if len(np.unique(ids))!=len(ids):
            raise ValueError("Duplicate cached event IDs")
        order=np.argsort(ids)
        requested=np.r_[core_ids,event_id]
        pos=np.searchsorted(ids[order],requested)
        if np.any(pos>=len(ids)) or not np.array_equal(ids[order[pos]],requested):
            raise ValueError("Prepared cache does not contain all paired events")
        ix=order[pos]
        expected=np.r_[data["led"][~flags.any(axis=1),j],data["led"][event_row,j]]
        if not np.allclose(model_target(ds,cfg["mode"])[ix],expected,atol=1e-6,rtol=0):
            raise ValueError("Cached targets disagree with saved predictions")
        time=np.asarray(getattr(ds,family+"_time_ps"))/1000
        mask=model_sample_mask(ds,cfg["mode"])
        waves=getattr(ds,family+"_windows")
        transform=getattr(ds,family+"_transform")
        # Use full preprocessed waveform for display, including clipped samples;
        # indicate which timing samples were excluded from the actual model.
        total=np.zeros((2,len(time)),float)
        square=np.zeros_like(total)
        for start in range(0,len(core_ids),256):
            x=np.asarray(transform.inverse(waves[ix[start:min(start+256,len(core_ids))]]),float)
            total+=x.sum(axis=0)
            square+=np.square(x).sum(axis=0)
        mean=total/len(core_ids)
        sd=np.sqrt(np.maximum(0,(square-len(core_ids)*mean**2)/(len(core_ids)-1)))
        example=np.asarray(transform.inverse(waves[ix[-1]]),float)
        for d,ax in enumerate(axes[j]):
            ax.fill_between(time,mean[d]-sd[d],mean[d]+sd[d],color="tab:blue",alpha=.22,label="Core mean ± SD")
            ax.plot(time,mean[d],color="tab:blue",lw=1,label="Core mean")
            ax.plot(time,example[d],color="tab:red",lw=.9,label="Shared outlier")
            if not mask.all():
                ax.fill_between(time,0,1,where=~mask,transform=ax.get_xaxis_transform(),
                                color="0.5",alpha=.1,label="Excluded samples")
            ax.set(title=f"{family.capitalize()} — detector {d+1}",
                   xlabel="Time relative to LED [ns]",ylabel="Amplitude [mV]")
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    fig.suptitle(f"{board} — event {event_id} | LED E={data['led'][event_row,0]:.1f} ps, T={data['led'][event_row,1]:.1f} ps")
    save(fig,out,f"{board.lower()}_shared_outlier_waveforms")
    (out/f"{board.lower()}_shared_outlier.json").write_text(json.dumps({
        "event_id":event_id,"led_ps":data["led"][event_row].tolist(),
        "ml_ps":data["ml"][event_row].tolist(),"core_events":len(core_ids),
        "selection":"largest minimum absolute LED residual among shared outliers"
    },indent=2),encoding="utf-8")


def region_flags(points, fences):
    return (points < fences["low_ps"][0]) | (points > fences["high_ps"][0])


def scatter_figure(boards, out, limit, central_only):
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    from matplotlib.patches import Rectangle
    # Match the physical scale of the central panels across all boards.
    extent=max(abs(v) for _,_,_,f,_ in boards
               for v in (f["low_ps"][0],f["high_ps"][0]))
    view=np.ceil(extent/50)*50 if central_only else limit
    fig,axes=plt.subplots(2,2,figsize=(9,9),sharex=True,sharey=True)
    fig.subplots_adjust(left=.15,right=.97,bottom=.10,top=.98,wspace=.05,hspace=.05)
    for i,(board,_,data,fences,_) in enumerate(boards):
        lo,hi=fences["low_ps"][0],fences["high_ps"][0]
        for j,key in enumerate(("led","ml")):
            ax=axes[i,j]
            outside=region_flags(data[key],fences).any(axis=1)
            xy=data[key][~outside]
            # Same physical bin extent for all panels, even in the full view.
            ax.hexbin(xy[:,0],xy[:,1],gridsize=70,
                      extent=(-extent,extent,-extent,extent),
                      mincnt=1,cmap="viridis",norm=LogNorm(),rasterized=True)
            if not central_only:
                ax.scatter(data[key][outside,0],data[key][outside,1],
                           s=12,c="tab:red",marker="o",alpha=.8)
                ax.add_patch(Rectangle((lo,lo),hi-lo,hi-lo,fill=False,
                                       edgecolor="0.4",linestyle="--",linewidth=.8))
                hidden=int(np.any(np.abs(data[key])>view,axis=1).sum())
                if hidden:
                    print(f"{board} {key}: {hidden} events outside full plot; included in statistics",flush=True)
            ax.set(xlim=(-view,view),ylim=(-view,view),aspect="equal")
            ax.text(.035,.965,f"{board} — {'LED' if key=='led' else 'ML Wide'}",
                    transform=ax.transAxes,ha="left",va="top",fontsize=14)
            ax.grid(alpha=.15)
            if central_only:
                ax.xaxis.set_major_locator(MultipleLocator(100))
                ax.yaxis.set_major_locator(MultipleLocator(100))
            else:
                ax.xaxis.set_major_locator(MultipleLocator(500))
                ax.yaxis.set_major_locator(MultipleLocator(500))
            for axis in (ax.xaxis,ax.yaxis):
                axis.set_major_formatter(FuncFormatter(lambda v,_: f"{v/1000:g}"))
            ax.tick_params(axis="both",labelsize=12)
            ax.label_outer()
    fig.supxlabel("Energy residual [ns]",y=.047,fontsize=14)
    fig.supylabel("Timing residual [ns]",x=.065,fontsize=14)
    save(fig,out,"central_scatter" if central_only else "residual_scatter")


def run(args):
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    hist,hax=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    rows,rmse_rows,region_rows,paired_rows,background_rows=[],[],[],[],[]
    boards=[]
    for board in ("UC","FBK"):
        paths=[getattr(args,board.lower()+"_"+c+"_run") for c in ("energy","timing")]
        data=paired_board(*paths)
        fences,_=tukey(data["led"],args.iqr_multiplier)
        for field in ("q1_ps","q3_ps","iqr_ps","low_ps","high_ps"):
            fences[field]=[fences[field][0]]*2
        flags=region_flags(data["led"],fences)
        boards.append((board,paths,data,fences,flags))
    for i,(board,paths,data,fences,flags) in enumerate(boards):
        memberships={key:region_flags(data[key],fences) for key in ("led","ml")}
        masks={key:membership.any(axis=1) for key,membership in memberships.items()}
        led_outer=masks["led"]
        if min(int((~m).sum()) for m in masks.values())<20:
            raise ValueError("Too few central events")
        for key in ("led","ml"):
            outer=masks[key]
            f=memberships[key]
            row=dict(board=board,method=key,matched=data["matched"],
                     central=int((~outer).sum()),outer=int(outer.sum()),
                     outer_fraction=float(outer.mean()),shared_outer=int(f.all(axis=1).sum()),
                     low_ps=fences["low_ps"][0],high_ps=fences["high_ps"][0],
                     fence_reference="energy_led",iqr_multiplier=args.iqr_multiplier)
            for name,mask in (("central",~outer),("outer",outer),
                              ("energy_selected",f[:,0]),("timing_selected",f[:,1])):
                x=data[key][mask]
                row[name+"_rho"]=float(np.corrcoef(x.T)[0,1]) if len(x)>2 and np.all(np.std(x,axis=0)>0) else None
            region_rows.append(row)
            print(f"{board} {key}: central={row['central']} outer={row['outer']} "
                  f"outer rho={row['outer_rho']}",flush=True)
        offsets=np.asarray(getattr(args,board.lower()+"_offsets_ps"),float)
        background_rows.append(dict(board=board,**background_estimate(
            data,fences,flags,args.gate_ps,offsets)))
        print(f"{board}: persistent outer={int((led_outer&masks['ml']).sum())}/"
              f"{int(led_outer.sum())}; new outer={int((~led_outer&masks['ml']).sum())}",flush=True)
        for j,(channel,path) in enumerate(zip(("energy","timing"),paths)):
            cfg=resolve_run_config(path)["fit"]
            rr=dict(board=board,channel=channel,n_full=data["matched"])
            ax=hax[i,j]
            values=np.concatenate([data[key][~masks[key],j] for key in ("led","ml")])
            bin_width=10.0 if channel=="energy" else 5.0
            edges=np.arange(np.floor(values.min()/bin_width)*bin_width,
                            np.ceil(values.max()/bin_width)*bin_width+0.5*bin_width,bin_width)
            for key,label,color in (("led","LED","tab:blue"),("ml","ML Wide","tab:orange")):
                outer=masks[key]
                full=data[key][:,j]
                x=full[~outer]
                d=describe(x,cfg,args.seed)
                rows.append(dict(board=board,channel=channel,method=label,
                                 matched=data["matched"],excluded=int(outer.sum()),**d))
                rr.update({f"{key}_n_core":len(x),f"{key}_full_rmse_ps":rmse(full),
                           f"{key}_core_rmse_ps":d["rmse_ps"],
                           f"{key}_outer_mse_share":float(np.sum(full[outer]**2)/np.sum(full**2))})
                ax.hist(x,bins=edges,density=False,histtype="step",color=color,label=label)
                print(f"{board} {channel} {label} | core RMSE={d['rmse_ps']:.3f} | "
                      f"CTR={d['ctr_ps']:.3f} | AD={d['anderson_darling']:.3f} | "
                      f"CTR/(2.355 sigma)={d['ctr_over_gaussian_fwhm']:.4f}",flush=True)
            rmse_rows.append(rr)
            # Fixed membership ONLY for measuring correctability.
            for name,mask in (("full",np.ones(data["matched"],dtype=bool)),
                              ("led_central",~led_outer),("led_outer",led_outer)):
                a,b=(data[key][mask,j] for key in ("led","ml"))
                va,vb=(float(np.var(x)) if len(x) else None for x in (a,b))
                ra,rb=rmse(a),rmse(b)
                paired_rows.append(dict(board=board,channel=channel,population=name,n=len(a),
                    led_rmse_ps=ra,ml_rmse_ps=rb,
                    led_variance_ps2=va,ml_variance_ps2=vb,
                    mse_relative_reduction=1-(rb/ra)**2 if ra else None,
                    variance_relative_reduction=1-vb/va if va else None,
                    persistent_outer=int((mask&masks["ml"]).sum()) if name=="led_outer" else None))
            ax.set(title=f"{board} {channel}",xlabel="Residual [ps]",ylabel=f"Events / {bin_width:g} ps")
            ax.legend();ax.grid(alpha=.2)
    write_csv(out/"core_normality.csv",rows)
    write_csv(out/"rmse_comparison.csv",rmse_rows)
    write_csv(out/"region_statistics.csv",region_rows)
    write_csv(out/"paired_correctability.csv",paired_rows)
    write_csv(out/"background_estimate.csv",background_rows)
    scatter_figure(boards,out,args.gate_ps,False)
    scatter_figure(boards,out,args.gate_ps,True)
    save(hist,out,"core_distributions")
    print("AD critical values are nominal: residual-based region selection is not included in the standard null calibration. Background estimate assumes uniform common delay and an ideal gate.",flush=True)
    if args.waveforms:
        for board,paths,data,_,flags in boards:
            waveform_example(board,paths,data,flags,args,out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for board in ("uc","fbk"):
        for channel in ("energy","timing"):
            p.add_argument(f"--{board}-{channel}-run",type=Path,required=True)
        p.add_argument(f"--{board}-offsets-ps",type=float,nargs=2,default=(0.,0.),
                       metavar=("ENERGY","TIMING"),help="Raw LED calibration offsets for uniform-background approximation")
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--iqr-multiplier",type=float,default=3,help="Common interval from LED energy quartiles")
    p.add_argument("--gate-ps",type=float,default=2000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--waveforms",action="store_true",help="Also plot a shared outlier and the core waveform envelope")
    p.add_argument("--cache-root",type=Path,help="Optional portable cache parent (for --waveforms)")
    args=p.parse_args()
    if args.gate_ps<=0: p.error("--gate-ps must be positive")
    run(args)


if __name__=="__main__":
    main()
