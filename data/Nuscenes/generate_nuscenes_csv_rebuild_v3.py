import json, argparse, random, os
from collections import defaultdict, Counter
from pathlib import Path

LABEL_GROUPS = {
    "vehicle": ("vehicle.",),
    "pedestrian": ("human.pedestrian",),
    "cyclist": ("vehicle.bicycle", "vehicle.motorcycle"),
    "traffic_cone": ("movable_object.trafficcone",),
    "barrier": ("movable_object.barrier",),
    "others": ()
}
LABEL_TO_ID = {name: idx for idx, name in enumerate(LABEL_GROUPS.keys())}

CAMERA_CHANNELS = [
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
]
LIDAR_CHANNEL = "LIDAR_TOP"
RADAR_CHANNELS = [
    "RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"
]

def must(p: Path):
    if not p.exists():
        raise FileNotFoundError(f"Missing file: {p}")
    return p

def load(path: Path):
    return json.load(open(must(path), "r", encoding="utf-8"))

def dom_group(name: str) -> str:
    for g, pre in LABEL_GROUPS.items():
        if any((name or "").startswith(p) for p in pre):
            return g
    return "others"

def infer_channel_from_path(fn: str) -> str:
    # Normalize separators
    if not isinstance(fn, str) or not fn:
        return ""
    parts = fn.replace("\\", "/").split("/")
    # try to find known channels in parts
    for p in parts:
        if p in (LIDAR_CHANNEL, *CAMERA_CHANNELS, *RADAR_CHANNELS):
            return p
    # heuristic: if path like samples/CAM_X/..., second segment might be channel
    try:
        idx = parts.index("samples")
        if idx + 1 < len(parts):
            cand = parts[idx + 1]
            return cand
    except ValueError:
        pass
    return ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--out", default="processed_nuscenes")
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--abs_paths", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    meta = root / args.version

    sample = load(meta/"sample.json")
    sdata  = load(meta/"sample_data.json")
    sann   = load(meta/"sample_annotation.json")
    inst   = {x["token"]: x for x in load(meta/"instance.json")}
    cats   = {x["token"]: x for x in load(meta/"category.json")}

    # Build anns_by_sample
    anns_by_sample = defaultdict(list)
    for a in sann:
        anns_by_sample[a["sample_token"]].append(a)

    # Build data_by_sample using inferred channel from filename
    FN_FIELD = None
    for k in ("filename","file_name","file"):
        if k in sdata[0]:
            FN_FIELD = k; break
    if FN_FIELD is None:
        for k,v in sdata[0].items():
            if isinstance(v,str) and ("/" in v or "\\" in v):
                FN_FIELD = k; break
    if FN_FIELD is None:
        FN_FIELD = "filename"
    print(f"[info] filename field detected as: {FN_FIELD}")

    data_by_sample = defaultdict(lambda: defaultdict(list))
    chan_counter = Counter()
    nochan = 0
    for sd in sdata:
        fn = sd.get(FN_FIELD, "")
        ch = infer_channel_from_path(fn)
        if not ch:
            nochan += 1
            continue
        data_by_sample[sd["sample_token"]][ch].append(sd)
        chan_counter[ch] += 1

    print(f"[info] inferred channels (top 15): {dict(chan_counter.most_common(15))}")
    print(f"[info] entries with non-inferable channel: {nochan}")

    # scene split
    by_scene = defaultdict(list)
    for s in sample:
        by_scene[s["scene_token"]].append(s["token"])
    import random as _r
    scenes = list(by_scene.keys())
    _r.Random(args.seed).shuffle(scenes)
    k = int(len(scenes) * args.train_ratio)
    train_scenes = set(scenes[:k])

    def label_for(sample_token):
        from collections import Counter as C
        c = C()
        for a in anns_by_sample.get(sample_token, []):
            cname = None
            inst_row = inst.get(a.get("instance_token",""))
            if inst_row and inst_row.get("category_token"):
                cat = cats.get(inst_row["category_token"])
                if cat: cname = cat.get("name")
            if cname is None:
                ctok = a.get("category_token","")
                if ctok:
                    cat = cats.get(ctok)
                    if cat: cname = cat.get("name")
            c[dom_group(cname or "others")] += 1
        name = c.most_common(1)[0][0] if c else "others"
        return name, LABEL_TO_ID[name]

    def choose_file(list_sd):
        if not list_sd: return ""
        # prefer keyframe
        key = [x for x in list_sd if x.get("is_key_frame") is True]
        sd = key[0] if key else list_sd[0]
        fn = sd.get(FN_FIELD, "")
        if fn and args.abs_paths:
            return str((root / fn).resolve())
        return fn or ""

    def paths_for(sample_token):
        lidar = ""
        cams = {c:"" for c in CAMERA_CHANNELS}
        radars = {r:"" for r in RADAR_CHANNELS}
        dat = data_by_sample.get(sample_token, {})
        for ch, sds in dat.items():
            if ch == "LIDAR_TOP":
                lidar = choose_file(sds)
            elif ch in CAMERA_CHANNELS:
                cams[ch] = choose_file(sds)
            elif ch in RADAR_CHANNELS:
                radars[ch] = choose_file(sds)
        return lidar, cams, radars

    rows_tr, rows_va = [], []
    for s in sample:
        tok = s["token"]
        label_name, label_id = label_for(tok)
        lidar, cams, radars = paths_for(tok)
        row = {
            "sample_token": tok,
            "scene_token": s["scene_token"],
            "timestamp": s["timestamp"],
            "label_id": label_id,
            "label_name": label_name,
            "lidar_path": lidar,
            "cams": cams,
            "radars": radars,
        }
        (rows_tr if s["scene_token"] in train_scenes else rows_va).append(row)

    # write CSV - FIXED VERSION
    import csv
    out_dir = root / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            # 添加RADAR通道列
            w.writerow(["sample_token","scene_token","timestamp","label_id","label_name",
                       "lidar_path", *CAMERA_CHANNELS, *RADAR_CHANNELS])
            for row in rows:  # 修复：使用row而不是r，避免与RADAR_CHANNELS中的r冲突
                w.writerow([
                    row["sample_token"], row["scene_token"], row["timestamp"],
                    row["label_id"], row["label_name"],
                    row["lidar_path"],
                    *[row["cams"].get(c,"") for c in CAMERA_CHANNELS],
                    *[row["radars"].get(radar_ch,"") for radar_ch in RADAR_CHANNELS]  # 修复：使用radar_ch而不是r
                ])

    write_csv(out_dir/"train.csv", rows_tr)
    write_csv(out_dir/"val.csv", rows_va)

    # stats
    def stats(rows, name):
        from collections import Counter as C
        cnt = C([r["label_name"] for r in rows])
        empty = sum((not r["lidar_path"]) and all(not r["cams"][c] for c in CAMERA_CHANNELS) for r in rows)
        print(f"[stats:{name}] labels={dict(cnt)}; empty_paths={empty}/{len(rows)}")

    stats(rows_tr, "train")
    stats(rows_va, "val")
    print("[ok] CSVs written to", out_dir)

if __name__ == "__main__":
    main()