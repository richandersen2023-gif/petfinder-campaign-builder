"""Convert LightGBM models to a compact JSON tree format evaluated by web/js/trees.js.
Each tree: parallel arrays f (feature), t (threshold), l/r (child index; negative = ~leaf), v (leaf values)."""
import sys, json, lightgbm as lgb
def conv(dump):
    trees = []
    for ti in dump["tree_info"]:
        f,t,l,r,v = [],[],[],[],[]
        def walk(n):
            if "leaf_index" in n or "leaf_value" in n and "split_feature" not in n:
                v.append(round(n["leaf_value"],6)); return ~(len(v)-1)
            assert n["decision_type"] == "<=", n["decision_type"]
            i = len(f); f.append(n["split_feature"]); t.append(n["threshold"]); l.append(0); r.append(0)
            l[i] = walk(n["left_child"]); r[i] = walk(n["right_child"]); return i
        root = walk(ti["tree_structure"])
        trees.append({"f":f,"t":t,"l":l,"r":r,"v":v,"root":root})
    return {"num_class": dump["num_class"], "features": dump["feature_names"], "trees": trees}
kind, src, dst = sys.argv[1:4]
if kind == "adoption":
    j = json.load(open(src)); out = conv(j["model"]); out["days"] = j["days"]; out["features"] = j["features"]
else:
    out = conv(lgb.Booster(model_file=src).dump_model())
json.dump(out, open(dst,"w"), separators=(",",":")); print(dst, "trees", len(out["trees"]))
