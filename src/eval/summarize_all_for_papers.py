#!/usr/bin/env python3
"""
Dump verified, zero-leakage statistics from all experiment JSONs (clean-84 and
archive_all105), dataset QA summary, split geometry tables, and per-tool error
analysis for manuscript tables and figures.
"""
import glob
import json
import os
import pandas as pd

ROOT = "/home/alifalah/Projects/silhouette_tcm"


def dump_dataset_and_splits():
    qa = pd.read_csv(f"{ROOT}/qa/tool_qa_summary.csv")
    with open(f"{ROOT}/splits/outer_5fold_v2_clean84.json") as f:
        sp = json.load(f)

    print("================ DATASET & QA SUMMARY ================")
    print(f"Total tools: {len(qa)} | Total frames: {int(qa['n_frames'].sum())}")
    print(
        f"Clips: left={int(qa['clip_left_frames'].sum())}, "
        f"right={int(qa['clip_right_frames'].sum())}, "
        f"bottom={int(qa['clip_bottom_frames'].sum())}"
    )
    print(f"Conditions (all 115): {qa['condition'].value_counts().to_dict()}")
    print(f"Geometries (all 115): {qa['type'].value_counts().to_dict()}")
    print(f"Flutes (all 115): {qa['flute_number'].value_counts(dropna=False).to_dict()}")
    print(
        f"Diameter mm: min={qa['diameter_mm'].min()}, max={qa['diameter_mm'].max()}, "
        f"median={qa['diameter_mm'].median()}"
    )
    print(
        f"Frames per tool: min={int(qa['n_frames'].min())}, max={int(qa['n_frames'].max())}, "
        f"median={qa['n_frames'].median():.1f}"
    )
    print(
        f"Horizontal runout max_dev_env (px): median={qa['cx_band10_max_dev_env'].median():.1f}, "
        f"max={qa['cx_band10_max_dev_env'].max():.1f}, std_median={qa['cx_band10_std'].median():.2f}"
    )
    print(
        f"Frames with specks removed: total={int(qa['frames_with_specks'].sum())}, "
        f"tools_with_specks={int((qa['frames_with_specks'] > 0).sum())}"
    )

    print("\n================ CLEAN-84 SPLIT SUMMARY ================")
    prim_n = sorted(sum((fd["test_normal"] for fd in sp["folds"]), []))
    prim_f = sorted(sum((fd["test_fractured"] for fd in sp["folds"]), []))
    print(f"Primary normal: {len(prim_n)} | Primary fractured: {len(prim_f)} | Total: {len(prim_n)+len(prim_f)}")
    for k, v in sp["supplementary"].items():
        print(f"  supplementary[{k}] ({len(v)}): {v}")
    for fd in sp["folds"]:
        print(
            f"  Fold {fd['fold']}: ae_train={len(fd['ae_train_normal'])}N, "
            f"val={len(fd['val_normal'])}N+{len(fd['val_fractured'])}F, "
            f"test={len(fd['test_normal'])}N+{len(fd['test_fractured'])}F"
        )

    prim_ids = set(prim_n + prim_f)
    qa_p = qa[qa["tool_id"].isin(prim_ids)].copy()
    qa_p["binary_class"] = qa_p["condition"].apply(lambda c: "normal" if c in ("new", "used") else "fractured")
    print("\nPrimary 84 by geometry x binary_class:")
    print(pd.crosstab(qa_p["type"], qa_p["binary_class"], margins=True))
    print("\nPrimary 84 by geometry x exact condition:")
    print(pd.crosstab(qa_p["type"], qa_p["condition"], margins=True))
    print("\nPrimary 84 by flutes x binary_class:")
    print(pd.crosstab(qa_p["flute_number"].fillna(-1), qa_p["binary_class"], margins=True))


def fmt_variant(label, v):
    m = v.get("all_primary", v.get("all_primary_105"))
    gm = v.get("geometry_matched", v.get("geometry_matched_96"))
    sup = v.get("supplementary", {})
    ba = m["balanced_accuracy"] * 100
    ba_ci = m["bootstrap_95ci"]["balanced_accuracy"]
    mf = m["macro_f1"] * 100
    mf_ci = m["bootstrap_95ci"]["macro_f1"]
    rec = m["recall"] * 100
    fpr = m["fpr"] * 100
    prec = (m["tp"] / (m["tp"] + m["fp"]) * 100) if (m["tp"] + m["fp"]) > 0 else float("nan")
    acc = m.get("accuracy", float("nan")) * 100
    auc = m.get("roc_auc", float("nan"))
    pr = m.get("pr_auc", float("nan"))
    gba = gm["balanced_accuracy"] * 100
    gmf = gm["macro_f1"] * 100
    gauc = gm.get("roc_auc", float("nan"))
    worn = sup.get("worn", {}).get("mean_flagged_rate", float("nan")) * 100
    dep = sup.get("deposit", {}).get("mean_flagged_rate", float("nan")) * 100
    art = sup.get("excluded_artifacts", {}).get("mean_flagged_rate", float("nan")) * 100
    tn = sup.get("excluded_taper_normal", {}).get("mean_flagged_rate", float("nan")) * 100
    tf = sup.get("excluded_taper_fractured", {}).get("mean_flagged_rate", float("nan")) * 100
    cm = f"TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}"
    return (
        f"  {label:24s}: BA={ba:5.2f} [{ba_ci[0]*100:4.1f},{ba_ci[1]*100:4.1f}] | "
        f"MF1={mf:5.2f} [{mf_ci[0]*100:4.1f},{mf_ci[1]*100:4.1f}] | "
        f"Acc={acc:5.1f} Rec={rec:5.1f} FPR={fpr:4.1f} Prec={prec:5.1f} | "
        f"AUC={auc:.3f} PR={pr:.3f} | {cm} | "
        f"M75 BA={gba:5.2f} MF1={gmf:5.2f} AUC={gauc:.3f} | "
        f"worn={worn:3.0f}% dep={dep:3.0f}% art={art:3.0f}% tN={tn:3.0f}% tF={tf:3.0f}%"
    )


def extract_blocks(d):
    """Return list of (block_name, eval_dict) from either schema."""
    if "summary" in d:
        return [("main", d)]
    blocks = []
    for k in ["primary_recon_latent", "cross_tool_patchcore", "dual_bank_v3", "primary_plus_dsi_v3"]:
        if k in d and isinstance(d[k], dict) and "summary" in d[k]:
            blocks.append((k, d[k]))
    return blocks


def dump_experiments(folder, label):
    files = sorted(glob.glob(f"{folder}/exp*.json"))
    print(f"\n================ {label} ({len(files)} experiments) ================")
    for fp in files:
        with open(fp) as f:
            d = json.load(f)
        name = os.path.basename(fp).replace(".json", "")
        print(f"\n--- {name} ---")
        # Main block
        if "summary" in d:
            for vk, v in d["summary"].items():
                print(fmt_variant(vk, v))
        if "primary_recon_latent" in d and "summary" in d["primary_recon_latent"]:
            for vk, v in d["primary_recon_latent"]["summary"].items():
                print(fmt_variant(vk, v))
        if "cross_tool_patchcore" in d:
            cdict = d["cross_tool_patchcore"].get("summary", d["cross_tool_patchcore"])
            for vk, v in cdict.items():
                if isinstance(v, dict) and ("all_primary" in v or "all_primary_105" in v):
                    print(fmt_variant(f"Cross:{vk}", v))
        if "dual_bank_v3" in d:
            v = d["dual_bank_v3"].get("summary", d["dual_bank_v3"])
            if "all_primary" in v:
                print(fmt_variant("DualBank:V3", v))
        if "primary_plus_dsi_v3" in d:
            v = d["primary_plus_dsi_v3"].get("summary", d["primary_plus_dsi_v3"])
            if "all_primary" in v:
                print(fmt_variant("V3+DSI", v))
            elif "V3" in v:
                print(fmt_variant("V3+DSI", v["V3"]))
        if "score_ablations" in d:
            print("  [score_ablations]:")
            for sk, sv in d["score_ablations"].items():
                sdict = sv.get("summary", sv)
                parts = []
                for vk in ["V1_p95", "V1_p99", "V2"]:
                    if vk in sdict and "all_primary" in sdict[vk]:
                        m = sdict[vk]["all_primary"]
                        parts.append(
                            f"{vk}: BA={m['balanced_accuracy']*100:.2f} MF1={m['macro_f1']*100:.2f} "
                            f"Rec={m['recall']*100:.1f} FPR={m['fpr']*100:.1f} AUC={m['roc_auc']:.3f}"
                        )
                print(f"    {sk:24s}: " + " || ".join(parts))


def dump_error_analysis():
    print("\n================ PER-TOOL ERROR ANALYSIS (KEY MODELS) ================")
    qa = pd.read_csv(f"{ROOT}/qa/tool_qa_summary.csv").set_index("tool_id")
    targets = [
        ("exp17b_trackG2_multiband_blend.json", "primary_recon_latent", ["V1_p95", "V2"]),
        ("exp00_dsi_baseline_csv_max.json", "main", ["V1_p95", "V2"]),
        ("exp01_dsi_refined_masks_b10.json", "main", ["V1_p95", "V2"]),
        ("exp09_trackG_blue_curve_mod_normalized.json", "main", ["V1_p95", "V2"]),
        ("exp13_trackD_patchcore_convnext.json", "primary_recon_latent", ["V1_p95", "V3"]),
        ("exp13_trackD_patchcore_convnext.json", "primary_plus_dsi_v3", ["V3"]),
        ("exp15_trackA_masked_ae256_bnd_z64.json", "primary_recon_latent", ["V1_p95", "V3"]),
        ("exp15_trackA_masked_ae256_bnd_z64.json", "primary_plus_dsi_v3", ["V3"]),
        ("exp14_trackA_convae256_std_z64.json", "primary_recon_latent", ["V2"]),
        ("exp16_trackB_cross_angle_mv256.json", "primary_recon_latent", ["V2"]),
        ("exp20_trackB_per_tool_periodic_nf.json", "primary_recon_latent", ["V1_p95"]),
    ]
    for fn, blk, vks in targets:
        fp = f"{ROOT}/results/{fn}"
        if not os.path.exists(fp):
            continue
        d = json.load(open(fp))
        bdict = d if blk == "main" else d.get(blk, {})
        if "oof_predictions" not in bdict:
            continue
        for vk in vks:
            if vk not in bdict["oof_predictions"]:
                continue
            preds = bdict["oof_predictions"][vk]
            # Handle list of dicts or dict of tool_id -> dict
            if isinstance(preds, dict):
                rows = [{"tool_id": k, **v} for k, v in preds.items()]
            else:
                rows = preds
            fps = [p for p in rows if p["y_true"] == 0 and p["y_pred"] == 1]
            fns = [p for p in rows if p["y_true"] == 1 and p["y_pred"] == 0]
            fp_str = ", ".join(
                f"{p['tool_id']}({qa.loc[p['tool_id'],'type']},{qa.loc[p['tool_id'],'condition']},D{qa.loc[p['tool_id'],'diameter_mm']})"
                for p in fps
            )
            fn_str = ", ".join(
                f"{p['tool_id']}({qa.loc[p['tool_id'],'type']},D{qa.loc[p['tool_id'],'diameter_mm']})"
                for p in fns
            )
            print(f"\n{fn.replace('.json','')} [{blk}:{vk}]: FP({len(fps)})=[{fp_str}] | FN({len(fns)})=[{fn_str}]")


if __name__ == "__main__":
    dump_dataset_and_splits()
    dump_experiments(f"{ROOT}/results", "CLEAN-84 COHORT")
    dump_experiments(f"{ROOT}/results/archive_all105", "ARCHIVE ALL-105 COHORT")
    dump_error_analysis()
