"""跑文字基线评对错率，写 results/demo.json（可复跑）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from text_baseline import evaluate  # noqa: E402


def main() -> None:
    result = evaluate()
    out = ROOT / "results" / "demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"n={result['n_questions']} correct={result['n_correct']} "
          f"accuracy={result['accuracy']:.3f} refused={result['n_refused']} -> {out}")


if __name__ == "__main__":
    main()
