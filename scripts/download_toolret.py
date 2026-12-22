# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Download ToolRet at pinned HF revisions, verify SHA-256, convert
parquet to local JSONL under data/toolret/ (gitignored).

ToolRet data declares NO licence: it is never vendored in this repo.
Only this script, the frozen split ids, and aggregate results are
published. Requires optional pyarrow (core stays stdlib-only):
    pip install pyarrow   # or: pip install -r requirements-toolret.txt
"""
import hashlib
import json
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "toolret"
DATASETS = {
    "queries": ("mangopy/ToolRet-Queries",
                "b8c76ad3349ff17497b6bdb28bb5b8f61a0f6445"),
    "tools": ("mangopy/ToolRet-Tools",
              "e06c38c75612b6536bd959e08cdd345894aba6a7"),
}
# (path, size, sha256) at the pinned revisions, from the HF API.
MANIFEST = {
    "queries": [
        [
            "apibank/queries-00000-of-00001.parquet",
            45023,
            "1e91b9c4f7e0b38946bf5c3272e15af73f0b446e4d546c52e09179b3a9709d3b"
        ],
        [
            "apigen/queries-00000-of-00001.parquet",
            352171,
            "7f6d6ee477ba98380816c418f51c445c937771ee557d73c0a575d0d30fd01a14"
        ],
        [
            "appbench/queries-00000-of-00001.parquet",
            29833,
            "e7efff5e12a7676df46ded343abfdd44cc3c4fbeacee3d6b89edec8a9022b5d7"
        ],
        [
            "autotools-food/queries-00000-of-00001.parquet",
            88101,
            "a780caf11c358db91552c6c75a7c8fe6312c73dcead3413543b9ccb1ffef6419"
        ],
        [
            "autotools-music/queries-00000-of-00001.parquet",
            1278393,
            "aff4630b7e8828b262df047b2db1172cf24b57c15e454261359f6e64e028487d"
        ],
        [
            "autotools-weather/queries-00000-of-00001.parquet",
            96147,
            "80203c8ee6070ca102b08eb90b134f9602e4d085ba2f4da4f89288e1edd5f68f"
        ],
        [
            "craft-math-algebra/queries-00000-of-00001.parquet",
            145294,
            "70993dcb4bc2b55f42994bed7f08b785d6af6baad941ee6973db26e2700b5df6"
        ],
        [
            "craft-tabmwp/queries-00000-of-00001.parquet",
            93220,
            "c86458e41e26ac631aea4223fb9e24803d1b8117e31c28265824c10d221cfdf5"
        ],
        [
            "craft-vqa/queries-00000-of-00001.parquet",
            85397,
            "014a4d68f6f55f74820139ea6008cbce91c609d8e0965aac94ac1599683d8d9b"
        ],
        [
            "gorilla-huggingface/queries-00000-of-00001.parquet",
            290310,
            "ed64800b722bc8e2b8520feb3e5defc3988b0cc858929396ffc930625e71f703"
        ],
        [
            "gorilla-pytorch/queries-00000-of-00001.parquet",
            33422,
            "b6423e142bab08ac0d7f9cdc1851a8e85a915970936139c795f697188b137ae0"
        ],
        [
            "gorilla-tensor/queries-00000-of-00001.parquet",
            24985,
            "5b037823ac75e503df7abb08c51dcf7843f86ffb8ff45a625a09f1589b8f1fc7"
        ],
        [
            "gpt4tools/queries-00000-of-00001.parquet",
            20023,
            "7171ba30b7930b76e3562d38c0cf74c2c778fbc429e2087234f8bef577ed7576"
        ],
        [
            "gta/queries-00000-of-00001.parquet",
            18173,
            "757560b5e587993e8fb05c9d3ad146016cdefa21b938bd50b78ad6045067bb08"
        ],
        [
            "metatool/queries-00000-of-00001.parquet",
            59240,
            "f4839301cd345a6b5eef1ebfd1710dfb209e5c9b6812a31ed8d7152979393ca0"
        ],
        [
            "mnms/queries-00000-of-00001.parquet",
            20327,
            "d591f2cf3974abe21c6c0462a935b53b807246b95ed4d7439d5d05e0e97973ca"
        ],
        [
            "restgpt-spotify/queries-00000-of-00001.parquet",
            212315,
            "a2dcd32971d6e807c437f09f3c09f84a2bc53a805468b98307ea41116c35e0a4"
        ],
        [
            "restgpt-tmdb/queries-00000-of-00001.parquet",
            693183,
            "aa8a256d7100b005f6258f60229b5c0350967be3b8b8d6e6b58dfa79a8059193"
        ],
        [
            "reversechain/queries-00000-of-00001.parquet",
            100619,
            "d4da51689cfc10f045e37bce6ffeb665e43a67faa9d71834abc84106603ad854"
        ],
        [
            "rotbench/queries-00000-of-00001.parquet",
            92990,
            "2f75a1caf9c105560b5da02bd17e733e7d4d7e57ed6e0696728ffc36dae00159"
        ],
        [
            "t-eval-dialog/queries-00000-of-00001.parquet",
            49204,
            "da566b97d930ce44b89bca85c2e7fa6acac6809110f76bb2e354a77a978ed97e"
        ],
        [
            "t-eval-step/queries-00000-of-00001.parquet",
            49745,
            "eddd81571593a320e09b96d3807350d81f5c2778087489844d73551fca14c899"
        ],
        [
            "taskbench-daily/queries-00000-of-00001.parquet",
            22675,
            "7357298960afafd3afcff91559cc14e95486e729798ef1b39af044e494cb8d15"
        ],
        [
            "taskbench-huggingface/queries-00000-of-00001.parquet",
            19567,
            "c94f6ca056dd0906fb0f0d2cd9abe4f98a077c368fc52af9dee14325ee60d58a"
        ],
        [
            "taskbench-multimedia/queries-00000-of-00001.parquet",
            23044,
            "0cebfcd50a061c48c043785f80db4ec48fbaa82f764db29f20b83f82b7e6d7e4"
        ],
        [
            "tool-be-honest/queries-00000-of-00001.parquet",
            166352,
            "e936b9dde7b3e7256662464a118b952c3873ea0b6086d0a328a568b7b35678cb"
        ],
        [
            "toolace/queries-00000-of-00001.parquet",
            618326,
            "49f7c861cec1799430680cea1df6cb98a10b33227f6cb183ac32375f396fcd5a"
        ],
        [
            "toolalpaca/queries-00000-of-00001.parquet",
            36261,
            "627659a13d1b30a76e94d91ea27b14b4bc3be30e3fd6cd727f58ca1665bb1fe2"
        ],
        [
            "toolbench-sam/queries-00000-of-00001.parquet",
            50343,
            "36075db0985db103afac9ad959f7974e79eb267c7d47fd31a6de4813e3a3802f"
        ],
        [
            "toolbench/queries-00000-of-00001.parquet",
            922485,
            "2bb32ea009d6ece37b1b785330247aacac037a20dd4522632cb3359809c8837d"
        ],
        [
            "toolemu/queries-00000-of-00001.parquet",
            93924,
            "f11491359b61bfb4a6f4d9bed2c45baab547938986e749e9eee555c667887020"
        ],
        [
            "tooleyes/queries-00000-of-00001.parquet",
            34642,
            "c28280ed0a3cb119cc22f3f6678610bd2b7d4f9acbe7b800f0452b9a8d8a5d09"
        ],
        [
            "toolink/queries-00000-of-00001.parquet",
            114950,
            "6ff2d524e1e79b8af96518e9d880ddf00cb8371e1bf58475011551b74d9d4a91"
        ],
        [
            "toollens/queries-00000-of-00001.parquet",
            230860,
            "344e08a552508c77cb58e87dc93f7090f5c4eedba771095e5cdf6c1b12243a79"
        ],
        [
            "ultratool/queries-00000-of-00001.parquet",
            134582,
            "5fc5fd59cab9e9a6852817ccb4645f81d47bf4394da232404d798c1be33d36b8"
        ]
    ],
    "tools": [
        [
            "code/tools-00000-of-00001.parquet",
            788678,
            "a5b1a8111a40128b1429fe53a490e627fd2832ebe2e641db5eeb695ecb4f0d9a"
        ],
        [
            "customized/tools-00000-of-00001.parquet",
            384413,
            "e3d0cf64f5d5321751401677c820c5e8c7df79bfd67a85c01e275fe573cbde41"
        ],
        [
            "web/tools-00000-of-00001.parquet",
            8143446,
            "57faceebd778b2cb74571dca0e71e8bc8078c11ba05dce0efc562e818d3950e6"
        ]
    ]
}

def fetch(repo, revision, path, size, sha):
    dest = OUT / "parquet" / repo.split("/")[1] / path
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
        return dest
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {repo}/{path} ({size} bytes)")
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if digest != sha:
        dest.unlink()
        raise SystemExit(f"SHA-256 mismatch for {path}: {digest} != {sha}")
    return dest


def main():
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("pyarrow required: pip install -r "
                         "requirements-toolret.txt")
    for kind, (repo, revision) in DATASETS.items():
        rows = []
        for path, size, sha in MANIFEST[kind]:
            table = pq.read_table(fetch(repo, revision, path, size, sha))
            config = path.split("/")[0]
            for row in table.to_pylist():
                row["config"] = config
                rows.append(row)
        out = OUT / f"{kind}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        print(f"{kind}: {len(rows)} rows -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
