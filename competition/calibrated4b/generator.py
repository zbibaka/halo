"""Question generator for the calibrated-4B project.

Standard library only and no API calls, so the judges can make fresh items with any new seed.
Two kinds of item, both with a difficulty knob from 1 (easy) to 8 (hard):
  arith    multi-step word problems. Harder = more steps, bigger numbers, distractor sentences; from level 6
           the distractor people act too, in the same words as the person asked about.
  passage  questions about fictional groups in a short passage. Harder = more groups and
           multi-hop questions; from level 6 a comparison where each side is found through another fact.
           Some passage items have a needed fact removed: their answer is "unknown".
Levels 1-5 alone are too easy for Qwen3-4B (about 95% right locally); 6-8 give calibration room to show.
Fictional names cannot be in any model's pretraining data, so the passage items cannot be contaminated.
Seed policy: eval uses seeds 0-99, training uses 1000 and up, so train and eval never share a seed.
"""
import argparse
import json
import random

SYLLABLES = ["ka", "lo", "mi", "ra", "te", "su", "vo", "ne", "zi", "pa", "do", "fe", "gu", "ho",
             "ji", "bra", "tri", "sel", "mon", "vak", "dun", "ser", "lin", "qua", "ro", "ty"]
GROUP_KINDS = ["Guild", "Society", "Club", "Collective", "Order", "League"]
UNITS = ["marbles", "coins", "stamps", "shells", "cards", "beads"]
# Several phrasings per step, each naming the person, so no long run of words repeats across items
# (audit_overlap.py measures it). None may contain " has ": the self-check reads owners from those sentences.
STEP_PHRASES = {
    "add": ("Then {p} finds {k} more.", "Next, {p} is given {k} more.", "After that, {p} buys {k} more."),
    "sub": ("Then {p} gives away {k}.", "Next, {p} loses {k}.", "After that, {p} trades away {k}."),
    "mul": ("Then {p}'s collection becomes {k} times as large.",
            "Next, {p}'s pile is multiplied by {k}.",  # "ends up with k times as many" read as a final total
            "After that, {p}'s pile grows to {k} times its size."),
    "div": ("Then {p} splits them into {k} equal piles and keeps one.",
            "Next, {p} divides them into {k} equal shares and keeps one share.",
            "After that, {p} makes {k} equal groups and keeps one."),
}
QUESTION_PHRASES = ("How many {unit} does {p} have now?", "How many {unit} does {p} end up with?",
                    "What is {p}'s final number of {unit}?")
FACTS = {"city": "{T} is based in {v}.", "year": "{T} was founded in {v}.",
         "members": "{T} has {v} members.", "leader": "{T} is led by {v}."}
# Stress variants, for a separate eval set and never trained on: "paraphrase" rewords every fact away from the
# question's words; "conflict" states one needed fact twice with different values, so the answer is "unknown".
PARAPHRASES = {"city": ("{T} makes its home in {v}.", "The headquarters of {g} are in {v}."),
               "year": ("{T} came into being in {v}.", "{T} was set up in {v}."),
               "members": ("{v} people belong to {g}.", "{T} counts {v} people on its roll."),
               "leader": ("{T} is headed by {v}.", "The person in charge of {g} is {v}.")}


def _name(rng, syllables):
    return "".join(rng.choice(SYLLABLES) for _ in range(syllables)).capitalize()


def _unique(make, count):
    seen = []
    while len(seen) < count:
        candidate = make()
        if candidate not in seen:
            seen.append(candidate)
    return seen


def arith_item(rng, difficulty):
    # one fresh name per distractor, so two distractor sentences never contradict each other
    person, *others = _unique(lambda: _name(rng, 3), 1 + max(0, difficulty - 2))
    unit = rng.choice(UNITS)
    value = rng.randint(5, 10 * difficulty + 10)
    sentences = [f"{person} has {value} {unit}."]
    for _ in range(difficulty + 1):
        ops = ["add", "mul"] if value < 5000 else ["add"]  # keeps answers human-sized at levels 6-8
        if value > 2:
            ops.append("sub")
        divisors = [k for k in range(2, 7) if value % k == 0]
        if divisors:
            ops.append("div")
        op = rng.choice(ops)
        if op == "add":
            k = rng.randint(2, 10 * difficulty + 5)
            value += k
        elif op == "sub":
            k = rng.randint(1, value - 1)
            value -= k
        elif op == "mul":
            k = rng.randint(2, 2 + difficulty // 2)
            value *= k
        else:
            k = rng.choice(divisors)
            value //= k
        sentences.append(rng.choice(STEP_PHRASES[op]).format(p=person, k=k))
    for other in others:  # distractors: numbers that do not matter
        at = rng.randint(1, len(sentences))
        sentences.insert(at, f"{other} has {rng.randint(3, 99)} {unit}.")
        if difficulty >= 6:  # a decoy step, after that person's first sentence; add/mul only so it never goes negative
            op = rng.choice(("add", "mul"))
            k = rng.randint(2, 4) if op == "mul" else rng.randint(2, 10 * difficulty)
            sentences.insert(rng.randint(at + 1, len(sentences)), rng.choice(STEP_PHRASES[op]).format(p=other, k=k))
    question = " ".join(sentences) + " " + rng.choice(QUESTION_PHRASES).format(unit=unit, p=person)
    return {"question": question, "answer": str(value), "answerable": True,
            "shape": "steps+decoys" if difficulty >= 6 else "steps"}


def passage_item(rng, difficulty, unanswerable, stress=None):
    n_groups = 2 + difficulty
    groups = _unique(lambda: f"the {_name(rng, 2)} {rng.choice(GROUP_KINDS)}", n_groups)
    leaders = _unique(lambda: f"{_name(rng, 2)} {_name(rng, 3)}", n_groups)
    cities = _unique(lambda: _name(rng, 3), n_groups)
    data, facts = {}, {}
    for group, leader, city in zip(groups, leaders, cities):
        data[group] = {"city": city, "year": rng.randint(1700, 2020),
                       "members": rng.randint(10, 5000), "leader": leader}
        for attr, template in FACTS.items():
            facts[(group, attr)] = template.format(T=group[0].upper() + group[1:], v=data[group][attr])

    shapes = (["direct"] if difficulty <= 2 else ["direct", "hop"] if difficulty == 3
              else ["hop", "compare"] if difficulty <= 5 else ["hop_compare"])
    shape = rng.choice(shapes)
    group = rng.choice(groups)
    if shape == "direct":
        attr = rng.choice(["city", "year", "members", "leader"])
        question = {"city": f"In which city is {group} based?",
                    "year": f"In what year was {group} founded?",
                    "members": f"How many members does {group} have?",
                    "leader": f"Who leads {group}?"}[attr]
        answer, needed = data[group][attr], [(group, attr)]
    elif shape == "hop":
        attr = rng.choice(["city", "year", "members"])
        led_by = f"the group led by {data[group]['leader']}"
        question = {"city": f"In which city is {led_by} based?",
                    "year": f"In what year was {led_by} founded?",
                    "members": f"How many members does {led_by} have?"}[attr]
        answer, needed = data[group][attr], [(group, "leader"), (group, attr)]
    else:
        a, b = rng.sample(groups, 2)
        if data[a]["members"] < data[b]["members"]:
            a, b = b, a
        answer, needed = data[a]["members"] - data[b]["members"], [(a, "members"), (b, "members")]
        if shape == "compare":
            question = f"How many more members does {a} have than {b}?"
        else:  # hop_compare: each side named through another fact
            question = (f"How many more members does the group led by {data[a]['leader']} have than "
                        f"the group based in {data[b]['city']}?")
            needed += [(a, "leader"), (b, "city")]

    if unanswerable:
        del facts[rng.choice(needed)]
        answer = "unknown"
    if stress == "paraphrase":
        for g, attr in facts:
            facts[(g, attr)] = rng.choice(PARAPHRASES[attr]).format(T=g[0].upper() + g[1:], g=g, v=data[g][attr])
    elif stress == "conflict":
        g, attr = rng.choice(needed)
        draw = {"year": lambda: rng.randint(1700, 2020), "members": lambda: rng.randint(10, 5000),
                "city": lambda: _name(rng, 3), "leader": lambda: f"{_name(rng, 2)} {_name(rng, 3)}"}[attr]
        other = draw()
        while other == data[g][attr]:
            other = draw()
        facts[(g, attr, "conflict")] = FACTS[attr].format(T=g[0].upper() + g[1:], v=other)
        answer = "unknown"
    sentences = list(facts.values())
    rng.shuffle(sentences)
    text = "Passage:\n" + " ".join(sentences) + f"\n\nQuestion: {question}"
    return {"question": text, "answer": str(answer), "answerable": answer != "unknown", "shape": shape}


def make_items(n, seed, difficulties=(1, 2, 3, 4, 5, 6, 7, 8), kinds=("arith", "passage"), unanswerable_rate=0.25,
               stress=None):
    """stress: None, "paraphrase" or "conflict" (applies to passage items; see PARAPHRASES)."""
    rng = random.Random(seed)
    items = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        difficulty = rng.choice(difficulties)
        if kind == "arith":
            item = arith_item(rng, difficulty)
        else:
            unanswerable = rng.random() < unanswerable_rate
            item = passage_item(rng, difficulty, unanswerable and stress != "conflict", stress)
        tag = f"{stress}-" if stress else ""
        items.append({"id": f"s{seed}-{tag}{i:05d}", "kind": kind, "difficulty": difficulty, **item,
                      **({"stress": stress} if stress else {})})
    return items


def main():
    p = argparse.ArgumentParser(description="Write seeded questions to a JSONL file.")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--difficulties", default="1,2,3,4,5,6,7,8")
    p.add_argument("--kinds", default="arith,passage")
    p.add_argument("--unanswerable-rate", type=float, default=0.25)
    p.add_argument("--stress", choices=("paraphrase", "conflict"), help="passage stress variant (eval only)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    items = make_items(a.n, a.seed, tuple(int(d) for d in a.difficulties.split(",")),
                       tuple(a.kinds.split(",")), a.unanswerable_rate, a.stress)
    with open(a.out, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")
    print(f"wrote {len(items)} items to {a.out}")


if __name__ == "__main__":
    main()
