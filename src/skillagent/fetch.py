"""Download the task files at fixed versions and check every checksum.

No task text is committed. MedCalc-Bench is CC-BY-SA 4.0 and holds patient notes,
LogicBench and SR-Agents are MIT.
"""

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import quote

from skillagent.paths import data_dir

SR_AGENTS = "277fd8d2bbd7d3b81a5cf4ffa6e87e18c7906e4f"
MEDCALC_HF = "915b1aad1fd2aa67790f369658cc365dfd440e90"
LOGICBENCH = "c014153303c98de4d5f09d41c3a235cd869be5c8"

_SR = f"https://raw.githubusercontent.com/oneal2000/SR-Agents/{SR_AGENTS}/data/bench"
_HF = f"https://huggingface.co/datasets/ncbi/MedCalc-Bench-v1.2/resolve/{MEDCALC_HF}"
_LB = f"https://raw.githubusercontent.com/Mihir3009/LogicBench/{LOGICBENCH}/data"

FILES = {
    "medcalcbench.json": (
        f"{_SR}/instances/medcalcbench.json",
        "814f6b082f56cf89dd9c50be7ab87b5bcb0e41633138951e42b38d6923c3244e",
    ),
    "logicbench.json": (
        f"{_SR}/instances/logicbench.json",
        "af5055caac041ea08cee47622f5d922b47b2ba0a8e3a60b87349599eeff1bdfe",
    ),
    "corpus.json.zip": (
        f"{_SR}/corpus/corpus.json.zip",
        "2e8abf91ad992bebe2c1bf87cb7b77996edf1828bf55ddeba44c456956673849",
    ),
    "medcalc_test.csv": (
        f"{_HF}/test_data_11_18_final.csv",
        "c9d219a30e43f50646b73fa5fe5fe86d1ef47e7d9b2c7403a0edb7f3e5290e3a",
    ),
    "medcalc_train.csv": (
        f"{_HF}/train_data_11_18_final.csv",
        "aaadfcee99122b1c88c227f69ce7614e7113e9c01ed190f021710f847db2b71c",
    ),
}

# LogicBench(Aug), the training set its authors publish. One file per rule.
LOGICBENCH_AUG = {
    "first_order_logic/bidirectional_dilemma":
        "5d685fc98ffee9a52b4f2171ce2da3f30c036ef80f14ef96dd20731f4972886f",
    "first_order_logic/constructive_dillema":
        "7448a293f70472c283bd50e2faad9b563d08e77ad8f576d3938bac6851207024",
    "first_order_logic/destructive_dillema":
        "7dc7f2551a8db9728cab947a5439b0ffd862ccd998478067bff5439a58c307d1",
    "first_order_logic/disjunctive_syllogism":
        "b4283f271f70dfdb56006a08a26621057973c371e1dd126664173ceaf88b5357",
    "first_order_logic/existential_instantiation":
        "f20d23f107a5854d623c3999c53ff2a51859092167c830879aa262c01285390b",
    "first_order_logic/hypothetical_syllogism":
        "7dc3381dc73a24a3ed8404ddb6d6267fd5680856395a8fbe9b7062bc0ce3eb0f",
    "first_order_logic/modus_ponens":
        "5dfa9b85c950c0c8f70f5247d463009229800d8c639abbd0df71ca80a359bd87",
    "first_order_logic/modus_tollens":
        "5db9ad4a0d91090ddd39937b560ba4a84ee5267b79b31d436a83ccc7ef0087cb",
    "first_order_logic/universal_instantiation":
        "e3d0333080e461232d2545d827e1de106302dbe66623a8f64614993e429c777b",
    "nm_logic/default_reasoning_default":
        "b4cde6b789fa7da6385fef53efb2461bdec7a73b8d5c85d241fcee2062ded8c7",
    "nm_logic/default_reasoning_irr":
        "b45cd0e9cafcccf504de0357dc6102e0954f38b9da2beb573051c7d7aebb6d7c",
    "nm_logic/default_reasoning_open":
        "04908ad885a45c25cb3ef0d2a306b20b6b205b28870a3d3b6ab528c6dcd0577c",
    "nm_logic/default_reasoning_several":
        "2ebe102aa247ae9849afc5c06d4035ea246e94c540c012c2f2722cf6b162959e",
    "nm_logic/reasoning_about_exceptions_1":
        "a75f0236db07dd68859ce2a8f5c9ea26dcdc532ea1d8137ef702b821dcef7068",
    "nm_logic/reasoning_about_exceptions_2":
        "f222beb2b21d6df16058d4cf4918a789a382f0b06c1a378675cfa0c539625856",
    "nm_logic/reasoning_about_exceptions_3":
        "4c2e8c59c6e4fdb1909f2837dda977cec0fe311b3604e702e7231b9502d19212",
    "nm_logic/reasoning_about_priority":
        "11452dc35ecdcfa68a097bc68a662deeb1887d0d3c71e9f70121a0ea6f20a621",
    "propositional_logic/bidirectional_dilemma":
        "a232fca813ae88480ebb55ea4c803ae014f438c85a3510e7c49b601012143c9d",
    "propositional_logic/commutation":
        "c59038c38801b88661f003a07bb41380e987914a4603679fa99da4c47c84a7d0",
    "propositional_logic/constructive_dillema":
        "326fd86a0c7b2662940fb2498fcd683f0efcbecedbc87cf4a0cd8de358b7f4b3",
    "propositional_logic/destructive_dillema":
        "752092b7850d2a5721941c6a3acb857399e6efaa1722b2c9bb7445af31f5c0f9",
    "propositional_logic/disjunctive_syllogism":
        "97ec219d4b12655d2d2174de6b936103b9d2d6418083d80d7319498504473287",
    "propositional_logic/hypothetical_syllogism":
        "252b541a1a84cd08ebde722b52c62e9e24e06b1809f30022c2e133fe15fe6113",
    "propositional_logic/material_implication":
        "8480d1b7878ec302b00dfb3ff3fb1ad7ae39346380549474ef216ca56bd1c8eb",
    "propositional_logic/modus_tollens":
        "a06ff5116e19b7ca89b18441d332aafc0e112c98a29ed459e1080e0e0129077b",
}
for _rule, _sha in LOGICBENCH_AUG.items():
    FILES[f"logicbench_aug/{_rule.replace('/', '__')}.json"] = (
        f"{_LB}/{quote('LogicBench(Aug)')}/{_rule}/data_instances.json",
        _sha,
    )

SKILLS_FILE = "skills.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(log=print) -> Path:
    """Download what is missing, verify all of it, and extract the skills we use."""
    root = data_dir()
    for name, (url, sha) in FILES.items():
        path = root / name
        if path.exists() and _sha256(path) == sha:
            continue
        log(f"downloading {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        got = _sha256(part)
        if got != sha:
            part.unlink()
            raise RuntimeError(f"{name}: checksum is {got}, expected {sha}")
        part.replace(path)
    _extract_skills(root)
    log(f"all files verified in {root}")
    return root


def _extract_skills(root: Path) -> None:
    """Keep the skills our task sets name. The full corpus is 232 MB and not needed."""
    wanted = {
        skill
        for name in ("medcalcbench.json", "logicbench.json")
        for inst in json.loads((root / name).read_text())
        for skill in inst["skill_annotations"]
    }
    with zipfile.ZipFile(root / "corpus.json.zip") as z:
        corpus = json.loads(z.read("corpus.json"))
    skills = [s for s in corpus if s["skill_id"] in wanted]
    missing = wanted - {s["skill_id"] for s in skills}
    if missing:
        raise RuntimeError(f"skills missing from the corpus: {sorted(missing)}")
    (root / SKILLS_FILE).write_text(json.dumps(skills, ensure_ascii=False, indent=1))
