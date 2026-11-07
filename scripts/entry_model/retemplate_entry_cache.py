#!/usr/bin/env python3
"""Copy a RoboTwin entry cache with a different model-text template and re-embed only the text.

Everything else stays byte-identical: detections, merged clouds, crops and crop features, F2G poses/features and the
object frame (for an object-frame cache), targets and the split. So a run on the copy differs from the source run
in the text alone (e.g. "{arm} arm: {instruction}" -> "{instruction}": the arm is no longer named).

Per sample: the bare VLA instruction is the stored ``vla_instruction`` or, for caches built before it was stored,
is recovered from ``instruction`` with the source template (robotwin_entry.recover_instruction); the new text is
model_text(sample, --text-template); text_feat is recomputed with the cache's frozen VLM (same model id, bare text
as in embed_vlm_features.py). The index gets the new text_template and a "retemplate" provenance entry.

  python scripts/entry_model/retemplate_entry_cache.py --config configs/entry_model/robotwin_place_mug_cardbox_d1104_objf_noarm.yaml
  ... --dry-run     # prints old -> new text for every sample; no model, writes nothing
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.utils.cli_config import apply_yaml_defaults  # noqa: E402


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML; its retemplate: section sets defaults")
    ap.add_argument("--source", default="data/entry_train/robotwin_place_mug_cardbox_d1104_objf")
    ap.add_argument("--out", default="data/entry_train/robotwin_place_mug_cardbox_d1104_objf_noarm")
    ap.add_argument("--text-template", default="{instruction}", help="new template; fields arm, instruction, skill, object")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--dry-run", action="store_true")
    apply_yaml_defaults(ap, "retemplate")
    return ap


def new_texts(source: str, template: str):
    """[(entry, old text, bare instruction, new text)] for every sample of the source cache."""
    from entry_vla.data.robotwin_entry import model_text, recover_instruction
    index = json.load(open(os.path.join(source, "index.json")))
    rows = []
    for e in index["episodes"]:
        z = np.load(os.path.join(source, e["file"]))
        fields = {k: str(z[k]) for k in ("arm", "skill", "object")}
        old = str(z["instruction"])
        # bare instruction: stored field if present, else parsed back out of the old text
        bare = str(z["vla_instruction"]) if "vla_instruction" in z.files else \
            recover_instruction(old, index["text_template"], fields)
        rows.append((e, old, bare, model_text({**fields, "vla_instruction": bare}, template)))
    return index, rows


def main():
    a = build_parser().parse_args()
    if "{instruction}" not in a.text_template:
        raise SystemExit("--text-template must contain {instruction}")
    if os.path.abspath(a.out) == os.path.abspath(a.source):
        raise SystemExit("--out must differ from --source (the source cache is never modified)")
    index, rows = new_texts(a.source, a.text_template)
    if a.dry_run:
        print(json.dumps({"dry_run": True, "source": a.source, "out": a.out, "old_template": index["text_template"],
                          "new_template": a.text_template, "samples": len(rows),
                          "examples": [{"old": o, "new": n} for _, o, _, n in rows[:6]]}, indent=1))
        return
    from entry_vla.models.vlm_features import VLMFeatures
    vlm = VLMFeatures.load(index["vlm"]["model_id"], a.device)     # the same frozen VLM as the source features
    shutil.copytree(a.source, a.out, dirs_exist_ok=True)
    for i, (e, old, bare, new) in enumerate(rows):
        path = os.path.join(a.out, e["file"])
        z = dict(np.load(os.path.join(a.source, e["file"])))
        # only the text and its feature change; crop features, clouds, poses are copied as they are
        z.update(instruction=np.array(new), vla_instruction=np.array(bare),
                 text_feat=vlm.text(new).astype(np.float16))
        np.savez_compressed(path + ".tmp.npz", **z)
        os.replace(path + ".tmp.npz", path)
        print(f"[{i + 1}/{len(rows)}] {old!r} -> {new!r}", flush=True)
    index["retemplate"] = {"source_cache": a.source, "old_text_template": index["text_template"],
                           "rule": "text and text_feat re-made; all other fields copied unchanged"}
    index["text_template"] = a.text_template
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=1)
    print(json.dumps({"samples": len(rows), "out": a.out, "text_template": a.text_template}))


if __name__ == "__main__":
    main()
