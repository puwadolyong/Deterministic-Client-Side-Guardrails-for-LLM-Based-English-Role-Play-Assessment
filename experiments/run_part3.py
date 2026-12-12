"""Re-run Part 3 of revision_audits.py only and merge it into results/revision_audits.json."""
import json, os
import revision_audits as RA
p = os.path.join(RA.RES, "revision_audits.json")
allout = json.load(open(p, encoding="utf-8"))
for attempt in range(3):
    try:
        allout["part3_shared_e3_e4"] = RA.part3_e3_e4_shared_eval(workers=4)
        break
    except AssertionError as e:
        print("retry:", e)
json.dump(allout, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(allout["part3_shared_e3_e4"]["shared_256_composition"], indent=1))
print(json.dumps(allout["part3_shared_e3_e4"]["local_policies_on_shared_256"], indent=1))
for j, v in allout["part3_shared_e3_e4"]["judge_reanalysis_on_shared_256"].items():
    print(j, {k: v[k] for k in v if k != "counts"}, {k: v["counts"].get(k) for k in ("conf_flag_contradicted", "conf_flag_verified_beyond_rule_defect", "conf_flag_exempt_fragment_expansion", "conf_flag_unverified_overreach")})
