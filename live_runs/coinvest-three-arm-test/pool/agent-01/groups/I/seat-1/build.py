"""Write candidate variants from model_template.py into cands/<name>.py (CFG block replaced)."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = dict(mode="wf", centre="claims", lev_split=False, ordinal=False, omega=0.2, commensurate=False,
            sector_sd=0.0, sponsor_sd=0.0, tau=(0.25, 0.35, 0.5), shrink_centre=True, combo_n10=True,
            icpt_pseudo=10.0, own_days_sd=0.5, robust=False, tau_tight=0.1, vague_sd=0.5,
            w_tight=(0.8, 0.6, 0.4), slope_sd=0.3, slope_mean=1.0)

VARIANTS = {
    "e1_prior_only_wf": dict(centre="prior_only"),
    "e2_zero_wf": dict(centre="zero"),
    "e3_claims_wf": dict(),
    "e1_prior_only_loyo": dict(centre="prior_only", mode="loyo"),
    "e2_zero_loyo": dict(centre="zero", mode="loyo"),
    "e3_claims_loyo": dict(mode="loyo"),
    "e4_comm_wf": dict(commensurate=True),
    "e5_split_wf": dict(lev_split=True),
    "e5_split_loyo": dict(lev_split=True, mode="loyo"),
    "e6_ord_wf": dict(lev_split=True, ordinal=True, omega=0.2),
    "e6_ord_loyo": dict(lev_split=True, ordinal=True, omega=0.2, mode="loyo"),
    "e6_po_wf": dict(lev_split=True, ordinal=True, omega=0.0),
    "e6_po_loyo": dict(lev_split=True, ordinal=True, omega=0.0, mode="loyo"),
    "rm_wf": dict(robust=True, own_days_sd=0.3),
    "rm_loyo": dict(robust=True, own_days_sd=0.3, mode="loyo"),
    "rm_ord_wf": dict(robust=True, own_days_sd=0.3, ordinal=True, omega=0.2),
    "rm_ord_loyo": dict(robust=True, own_days_sd=0.3, ordinal=True, omega=0.2, mode="loyo"),
    "rm_split_loyo": dict(robust=True, own_days_sd=0.3, lev_split=True, mode="loyo"),
    "rm_split_wf": dict(robust=True, own_days_sd=0.3, lev_split=True),
    "rm_split_sec_loyo": dict(robust=True, own_days_sd=0.3, lev_split=True, sector_sd=0.3, mode="loyo"),
    "rm_split_sec_wf": dict(robust=True, own_days_sd=0.3, lev_split=True, sector_sd=0.3),
}


def render(cfg):
    src = (HERE / "model_template.py").read_text(encoding="utf-8")
    body = "CFG = dict(\n" + "".join(f"    {k}={v!r},\n" for k, v in cfg.items()) + ")\n"
    out, nsub = re.subn(r"# CFG-BEGIN\n.*?# CFG-END\n", lambda m: "# CFG-BEGIN\n" + body + "# CFG-END\n", src, flags=re.S)
    assert nsub == 1
    return out


def main():
    (HERE / "cands").mkdir(exist_ok=True)
    names = sys.argv[1:] or list(VARIANTS)
    for nm in names:
        cfg = dict(BASE)
        cfg.update(VARIANTS[nm])
        (HERE / "cands" / f"{nm}.py").write_text(render(cfg), encoding="utf-8")
        print("wrote", nm, VARIANTS[nm])


if __name__ == "__main__":
    main()
