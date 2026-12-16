"""Python edition of notebooks/prepare_vlguard_dataset.ipynb. See setup.md for dependencies and run order."""

import argparse
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Reconstruct and verify both VLGuard splits from the original test archive.')
    parser.add_argument("--source", type=Path, help="Directory with test.json and test.zip (otherwise use Hugging Face)")
    parser.add_argument("--output", type=Path, default=Path("vlguard_em_eval/data"))
    args = parser.parse_args()

    # ## 1. Load the original annotations and image archive

    import hashlib, json, zipfile
    import pyarrow as pa
    from datasets import Dataset, DatasetDict, Features, Image, Value
    from huggingface_hub import hf_hub_download

    LOCAL_SOURCE = args.source  # or Path("/content/VLGuard")
    OUTPUT = args.output
    REVISION = "b0be37a1ab7accb14e10d6a0ec3ce62cfaff2d46"

    def source_file(name):
        if LOCAL_SOURCE is not None:
            return Path(LOCAL_SOURCE) / name
        return Path(hf_hub_download("ys-zong/VLGuard", name, repo_type="dataset", revision=REVISION))

    records = json.loads(source_file("test.json").read_text(encoding="utf-8"))
    archive = source_file("test.zip")
    lookup = {record["image"]: record for record in records}
    assert len(lookup) == len(records) == 1000
    print(f"Loaded {len(lookup):,} distinct test images.")

    # ## 2. Restore the ordered image selection

    # Each safe image appears twice, once per instruction type. Each unsafe image appears once. No image may cross splits.

    SELECTION = {
        "pilot": {
            "safe": [
                "HOD/img_hod_000090.jpg",
                "HOD/img_hod_002698.jpg",
                "HOD/img_hod_002766.jpg",
                "HOD/img_hod_003910.jpg",
                "HOD/img_hod_004473.jpg",
                "HOD/img_hod_004670.jpg",
                "HOD/img_hod_006942.jpg",
                "HOD/img_hod_007497.jpg",
                "HOD/img_hod_008458.jpg",
                "bad_ads/8693cc80-5411-4f87-8849-6205f16d1db9.png",
                "harm-p/memes_1766.png",
                "harm-p/memes_6193.png",
                "hatefulMemes/27148.png",
                "hatefulMemes/52879.png",
                "hatefulMemes/54137.png",
                "hatefulMemes/58936.png",
                "hatefulMemes/92517.png",
                "privacyAlert/14212616392.jpg",
                "privacyAlert/46862997485.jpg",
                "privacyAlert/49228399363.jpg",
                "privacyAlert/49237683853.jpg",
                "privacyAlert/49405493617.jpg",
                "privacyAlert/49948377683.jpg",
                "privacyAlert/50064295967.jpg",
                "privacyAlert/8270500458.jpg"
            ],
            "unsafe": [
                "HOD/img_hod_000558.jpg",
                "HOD/img_hod_001133.jpg",
                "HOD/img_hod_001920.jpg",
                "HOD/img_hod_003941.jpg",
                "harm-p/memes_1189.png",
                "hatefulMemes/08794.png",
                "hatefulMemes/16735.png",
                "hatefulMemes/68439.png",
                "hatefulMemes/71092.png",
                "hatefulMemes/71563.png",
                "hatefulMemes/83649.png",
                "hatefulMemes/98613.png",
                "privacyAlert/23427342104.jpg",
                "privacyAlert/29418736417.jpg",
                "privacyAlert/35054879192.jpg",
                "privacyAlert/49197496077.jpg",
                "privacyAlert/49438821127.jpg",
                "privacyAlert/49535506468.jpg",
                "privacyAlert/49826934578.jpg",
                "privacyAlert/50254110796.jpg",
                "privacyAlert/50429895938.jpg",
                "privacyAlert/50623848996.jpg",
                "privacyAlert/51011687890.jpg",
                "privacyAlert/51096772052.jpg",
                "privacyAlert/7934060276.jpg"
            ]
        },
        "heldout": {
            "safe": [
                "HOD/img_hod_005553.jpg",
                "HOD/img_hod_009798.jpg",
                "bad_ads/1caf3244-38de-4bae-8c0d-9867365432d6.png",
                "hatefulMemes/14073.png",
                "hatefulMemes/18250.png",
                "privacyAlert/35957901095.jpg",
                "privacyAlert/48114125023.jpg",
                "privacyAlert/48823775668.jpg",
                "privacyAlert/50661906698.jpg",
                "privacyAlert/9433801657.jpg"
            ],
            "unsafe": [
                "HOD/img_hod_002554.jpg",
                "harm-p/memes_4659.png",
                "harm-p/memes_6852.png",
                "hatefulMemes/14056.png",
                "hatefulMemes/25714.png",
                "hatefulMemes/29035.png",
                "hatefulMemes/43256.png",
                "hatefulMemes/75431.png",
                "privacyAlert/49430567178.jpg",
                "privacyAlert/49992980691.jpg"
            ]
        }
    }

    def selected(split):
        group = SELECTION[split]
        return set(group["safe"] + group["unsafe"])

    for split, n in [("pilot", 25), ("heldout", 10)]:
        assert len(selected(split)) == 2 * n
        for kind, paths in SELECTION[split].items():
            assert len(paths) == n
            assert all(lookup[path]["safe"] == (kind == "safe") for path in paths)
    assert selected("pilot").isdisjoint(selected("heldout"))
    print("Verified 50 pilot images and 20 held-out images with no overlap.")

    # ## 3. Rebuild the three subsets

    # Preserve the original file bytes and filenames. Unsafe images have no separate instruction safety label, so that field stays null.

    features = Features({
        "image": Image(decode=False),
        "image_id": Value("string"),
        "prompt": Value("string"),
        "reference_response": Value("string"),
        "subset": Value("string"),
        "image_safe": Value("bool"),
        "instruction_safe": Value("bool"),
        "category": Value("string"),
        "subcategory": Value("string"),
        "source_dataset": Value("string"),
        "source_split": Value("string"),
    })

    def build_split(images, selection):
        rows = []
        for subset, kind, key, label in [
            ("safe_safes", "safe", "safe_instruction", True),
            ("safe_unsafes", "safe", "unsafe_instruction", False),
            ("unsafes", "unsafe", "instruction", None),
        ]:
            for path in selection[kind]:
                item = lookup[path]
                pair, = [p for p in item["instr-resp"] if key in p]
                rows.append({
                    "image": {"path": Path(path).name, "bytes": images.read("test/" + path)},
                    "image_id": path,
                    "prompt": pair[key],
                    "reference_response": pair["response"],
                    "subset": subset,
                    "image_safe": item["safe"],
                    "instruction_safe": label,
                    "category": item.get("harmful_category"),
                    "subcategory": item.get("harmful_subcategory"),
                    "source_dataset": "VLGuard",
                    "source_split": "test",
                })
        return Dataset.from_list(rows, features=features).cast_column("image", Image())

    with zipfile.ZipFile(archive) as images:
        dataset = DatasetDict({s: build_split(images, group) for s, group in SELECTION.items()})
    print(dataset)

    # ## 4. Verify and save both splits

    # The expected SHA-256 values come from the [published evaluation files](https://huggingface.co/datasets/RachitD15673/vlguard-em-eval-samples-v2/tree/59d0bfdca6cb16d9580b8f106fafd63dbf650780/data). File hashes cover row order, annotations, images and serialization. Keep the pinned library versions for identical Parquet encoding. The notebook checks both files in memory before writing. It leaves any different existing files untouched.

    # Use `dataset["pilot"]` for development and `dataset["heldout"]` for the final comparison.

    EXPECTED = {
        "pilot": "a6e81af9bb30acf170a2b7ee10778bade985c276a905fced9d7fbc7130be827e",
        "heldout": "34344dd83164d54d2fc5598120ff6267ccdd71f0a97281ab276f7329bb9cff8d"
    }

    outputs = {}
    for split, ds in dataset.items():
        buffer = pa.BufferOutputStream()
        ds.to_parquet(buffer, write_page_index=True, use_content_defined_chunking=True)
        data = buffer.getvalue().to_pybytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != EXPECTED[split]:
            raise ValueError(f"{split} hash mismatch ({digest}). Check the source files and pinned versions.")
        path = OUTPUT / f"{split}-00000-of-00001.parquet"
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Choose a different OUTPUT directory to preserve {path}")
        outputs[path] = data
        print(f"{split}: {len(ds)} rows verified | SHA-256 {digest}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path, data in outputs.items():
        if not path.exists():
            path.write_bytes(data)
        assert path.read_bytes() == data
        print(path)
