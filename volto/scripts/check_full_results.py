"""检查全量实验的结果完整性：Table II 180 格、Table III 18 格、其余表。

用法：
    python -m volto.scripts.check_full_results
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "full"

DATASETS = ["vox", "cmu", "fsc"]
MODELS = ["tdnn", "ecapa", "resnetse", "res2net", "eres2net", "campplus"]
METHODS = ["clean", "stage1", "cuda", "sn", "emn", "rue", "tue", "wavefuzz",
           "volto_plus", "volto_star"]


def main():
    missing = []
    for ds in DATASETS:
        for m in METHODS:
            for model in MODELS:
                p = RES / f"{model}_{m}_{ds}.json"
                if not p.exists():
                    missing.append(str(p.relative_to(ROOT)))
    print(f"Table II: {180 - len(missing)}/180 已落盘")
    if missing:
        print("缺失：")
        for x in missing[:30]:
            print("  -", x)
        if len(missing) > 30:
            print(f"  ... 共 {len(missing)} 个")

    ver = list((RES / "verify").glob("*.json")) if (RES / "verify").exists() else []
    print(f"Table III: {len(ver)}/18 验证结果")
    for name in ["table2_vox.md", "table2_cmu.md", "table2_fsc.md",
                 "table3_vox.md", "table4_vox.md", "table4_cmu.md",
                 "table4_fsc.md", "table5.md", "table6.md", "table7.md",
                 "table8_vox_volto_plus.md", "table8_vox_volto_star.md"]:
        p = RES / name
        print(f"  {'OK ' if p.exists() else 'MISS'} {name}")


if __name__ == "__main__":
    main()
