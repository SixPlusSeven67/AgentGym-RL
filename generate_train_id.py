import json
import random

TRAIN_ITEM_RANGE = {
    "nq": (51713, 130881),
    "hotpotqa": (130881, 221328),
}
TEST_ITEM_RANGE = {
    # "nq": (0, 3610),
    "nq": (51713, 130881),
    "triviaqa": (3610, 14923),
    "popqa": (14923, 29190),
    "hotpotqa": (29190, 36595),
    # "2wikimultihopqa": (36595, 49171),
    # "musique": (49171, 51588),
    # "bamboogle": (51588, 51713),
}
OUTPUT_FILE = "searchqa_train_all_lite.json"
NUM_SAMPLES = 2500

all_items = []

for dataset, (start, end) in TEST_ITEM_RANGE.items():
    sampled_ids = random.sample(range(start, end), NUM_SAMPLES)
    for item_id in sampled_ids:
        all_items.append({"item_id": f"search_{item_id}"})

random.shuffle(all_items)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(all_items, f, ensure_ascii=False, indent=2)

print(f"已生成 {OUTPUT_FILE}，共 {len(all_items)} 个样本。")
