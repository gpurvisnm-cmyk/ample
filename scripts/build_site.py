"""Assemble the report: site/index.html from site/template.html + site/body.html,
with tables computed from results/*/analysis.json and figures copied from
figures/, and optionally site/ample.pdf printed by headless Chrome.

    python scripts/build_site.py [--pdf]

Run scripts/analyze.py first; the tables are never typed by hand.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def pp(x):
    return f"{100 * x:+.1f}"


def ci(lo, hi):
    return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"


def table(head, rows, caption=None):
    out = ['<div class="table-wrap"><table class="data">']
    if caption:
        out.append(f"<caption>{caption}</caption>")
    out.append("<thead><tr>" + "".join(f'<th scope="col">{h}</th>' for h in head) + "</tr></thead><tbody>")
    out += ["<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows]
    return "\n".join(out + ["</tbody></table></div>"])


def arms(A):
    names = {"retain": "retain", "fresh": "fresh sample", "reconsider": "reconsider", "retrieve": "retrieve"}
    rows = []
    for a, lab in names.items():
        v = A["arms"][a]
        rows.append([lab, pct(v["em"]), f"{v['f1']:.3f}",
                     "–" if a == "retain" else f"{v['recovered']}/{v['initially_wrong']}",
                     "–" if a == "retain" else f"{v['harmed']}/{v['initially_right']}"])
    rows.append(["hindsight oracle (best arm per question)", pct(A["oracle_all_arms_em"]), "", "", ""])
    return table(["arm", "EM", "F1", "recovered", "harmed"], rows,
                 "Held-out, n = 200. Recovered: initially wrong, right after the intervention. Harmed: the reverse.")


def budget(A):
    rows = []
    for b, v in A["allocation"]["by_budget"].items():
        if b == "1.0":
            continue
        p = v["combined_minus_confidence"]
        lab = f"{int(float(b) * 100)}%" + (" (primary)" if b == "0.5" else "")
        rows.append([lab, pct(v["combined_em"]), pct(v["confidence_em"]), pp(p["diff"]), ci(p["ci_low"], p["ci_high"]),
                     f"{p['b_only']} / {p['a_only_wrong']}", f"{p['mcnemar_p']:.2f}", pct(v["oracle_em"]),
                     pct(v["random_expected_em"])])
    return table(["budget", "combined", "confidence", "diff (pp)", "95% CI", "discordant", "McNemar p", "oracle", "random"],
                 rows, "Questions ranked for retrieval by each dev-fitted policy; the rest keep their initial answer. "
                 "Discordant: questions only the combined policy got right / only confidence got right. "
                 "Paired bootstrap over questions, B = 10,000.")


def h2(A):
    rows = []
    for g in ("0-1", "2-3", "4"):
        v = A["h2"][g]
        rows.append([g.replace("-", "–"), v["n"], pct(v["retain_em"]), pct(v["reconsider_em"]), pct(v["retrieve_em"]),
                     f"{pp(v['T_mean'])} {ci(*v['T_ci'])}"])
    return table(["sufficiency", "n", "retain", "reconsider", "retrieve", "retrieve − reconsider (pp)"], rows,
                 "Groups fixed before held-out scoring. Intervals are paired bootstraps within the group.")


def cost(C):
    names = {"retain": "retain initial answer", "always retrieve": "always retrieve",
             "confidence-only @50%": "confidence-only, 50% budget", "combined @50%": "combined, 50% budget (primary)",
             "combined @100%": "combined, 100% allowance"}
    rows = [[lab, pct(C["policies"][k]["em"]), f"{C['policies'][k]['mean_prompt_tokens']:,.0f}",
             f"{C['policies'][k]['mean_gen_tokens']:,.0f}", f"{C['policies'][k]['mean_wall_s']:.1f}"]
            for k, lab in names.items()]
    return table(["policy", "EM", "prompt tokens", "generated tokens", "seconds"], rows,
                 "Mean per question of the calls each policy makes: retain = initial answer; retrieve adds the "
                 "retrieve call; the combined policy adds a sufficiency call on every question. Seconds are "
                 "wall-clock estimates on the study hardware (section 11). Post hoc (scripts/cost_comparison.py).")


def agreement(D):
    a = D["ai_annotation_agreement"]
    head = ["second rater \\ scorer"] + [str(i) for i in range(5)]
    rows = [[str(i)] + [str(c) for c in row] for i, row in enumerate(a["confusion_rows_ai_cols_model"])]
    return table(head, rows, f"Dev items with both ratings, n = {a['n']}. Rows: second rater (a second language model, not a person). "
                 f"Columns: the Qwen sufficiency scorer. Quadratic-weighted κ = {a['quadratic_kappa']:.2f}; "
                 f"exact agreement {pct(a['exact_agreement'])}; within one point {pct(a['within_1'])}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true")
    args = ap.parse_args()
    A = json.loads((ROOT / "results/evaluation/analysis.json").read_text())
    D = json.loads((ROOT / "results/development/analysis.json").read_text())
    C = json.loads((ROOT / "results/evaluation/cost_comparison.json").read_text())
    body = (SITE / "body.html").read_text()
    for marker, html in [("arms", arms(A)), ("budget", budget(A)), ("h2", h2(A)), ("agreement", agreement(D)), ("cost", cost(C))]:
        body = body.replace(f"<!--TABLE:{marker}-->", html)
    assert "<!--TABLE" not in body, "unfilled placeholder"
    (SITE / "index.html").write_text((SITE / "template.html").read_text().replace("<!--CONTENT-->", body))
    (SITE / "figures").mkdir(exist_ok=True)
    for f in (ROOT / "figures").glob("*.png"):
        shutil.copy(f, SITE / "figures" / f.name)
    print("wrote", SITE / "index.html")
    if args.pdf:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--virtual-time-budget=15000", f"--print-to-pdf={SITE / 'ample.pdf'}",
                        (SITE / "index.html").as_uri()], check=True, capture_output=True)
        print("wrote", SITE / "ample.pdf")


if __name__ == "__main__":
    main()
