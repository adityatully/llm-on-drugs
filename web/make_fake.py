"""Write the single hand-authored demo fixture. No model is involved."""

import base64
import json
import random
from pathlib import Path

SEED = 731
CHANGE_MAX = 3.0


def pieces(text):
    # Mark subword boundaries explicitly so substitutions stay aligned.
    return text.split("|")


def make_run():
    normal = pieces(
        "Every| night|,| the| light|house| keeper| climbed| the| narrow| stairs"
        "| and| lit| the| lamp|.|\nOne| evening|,| a| little| boat| flashed| back|."
        "| By| dawn|,| they| had| in|vented| a| language| of| their| own|."
    )
    drugged = pieces(
        "Every| spring|,| a| moon|beam| collector| rode| a| silver| whale"
        "| to| wake| sleeping| stars|.|\nLast| Tuesday|,| one| tiny| planet| sang| along|."
        "| At| midnight|,| we| all| whis|pered| in| ribbons| of| blue| light|."
    )
    assert len(normal) == len(drugged)
    split = normal.index("\nOne")
    paint = [0.0] + [0.4] * (split - 1) + [1.0] * (len(normal) - split)

    rng = random.Random(SEED)
    values = (dose * rng.random() * CHANGE_MAX for dose in paint for _ in range(36 * 33))
    data = bytes(round(255 * min(value, CHANGE_MAX) / CHANGE_MAX) for value in values)
    return {
        "format": 1,
        "prompt": "Tell me a tiny story about a lighthouse.",
        "drug": "hallucinogen",
        "seed": SEED,
        "normal": {"tokens": normal, "paint": paint},
        "drugged": {"tokens": drugged, "dose": paint},
        "change": {
            "shape": [len(drugged), 36, 33],
            "max": CHANGE_MAX,
            "data": base64.b64encode(data).decode("ascii"),
        },
        "repairs": [],
        "seconds": 0.0,
    }


if __name__ == "__main__":
    Path(__file__).with_name("fake_run.json").write_text(
        json.dumps(make_run(), indent=2) + "\n", encoding="utf-8"
    )
