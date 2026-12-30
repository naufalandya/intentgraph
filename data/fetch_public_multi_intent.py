from __future__ import annotations

import json
import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "public"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Public canonical MixSNIPS_clean and MixATIS_clean test sets from the official AGIF/GL-GIN/MISCA benchmark repo
SOURCES = {
    "mixsnips_test.txt": [
        "https://raw.githubusercontent.com/LooperXX/AGIF/master/data/MixSNIPS_clean/test.txt",
        "https://raw.githubusercontent.com/VinAIResearch/MISCA/main/data/MixSNIPS_clean/test.txt",
    ],
    "mixatis_test.txt": [
        "https://raw.githubusercontent.com/LooperXX/AGIF/master/data/MixATIS_clean/test.txt",
        "https://raw.githubusercontent.com/VinAIResearch/MISCA/main/data/MixATIS_clean/test.txt",
    ],
}


def parse_slu_file(raw_text: str) -> list[dict]:
    """Parse BIO slot + '#' multi-intent CoNLL format used by MixSNIPS_clean / MixATIS_clean."""
    records: list[dict] = []
    tokens: list[str] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            if tokens:
                # Last token line may be intent line if separated cleanly
                tokens = []
            continue
        parts = s.split()
        if len(parts) == 1 and tokens:
            # Multi-intent label line separated by '#'
            intents = [x.strip() for x in parts[0].split("#") if x.strip()]
            records.append({"text": " ".join(tokens), "intents": intents})
            tokens = []
        else:
            tokens.append(parts[0])
    return records


def main() -> None:
    summary = {}
    for fname, urls in SOURCES.items():
        downloaded = None
        for u in urls:
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "intentgraph-fetcher/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    downloaded = resp.read().decode("utf-8")
                    print(f"Downloaded {fname} from {u} ({len(downloaded)} bytes)")
                    break
            except Exception as exc:
                print(f"  Fallback from {u}: {exc}")
        if downloaded:
            raw_path = OUT_DIR / fname
            raw_path.write_text(downloaded, encoding="utf-8")
            parsed = parse_slu_file(downloaded)
            jsonl_path = OUT_DIR / fname.replace(".txt", ".jsonl")
            jsonl_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in parsed) + "\n",
                encoding="utf-8",
            )
            multi = sum(1 for r in parsed if len(r["intents"]) >= 2)
            uniq = sorted({i for r in parsed for i in r["intents"]})
            summary[fname] = {
                "total": len(parsed),
                "multi_intent_count": multi,
                "unique_intents": len(uniq),
                "sample": parsed[0] if parsed else None,
            }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
