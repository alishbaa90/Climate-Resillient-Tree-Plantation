"""Offline test of the EcoCrop reference lookup (no server, no login, no network).

Run from the tree-rag folder (venv active):
    py test_lookup.py

Needs data/species_traits.json and data/species.json. For every question it prints the answer, or
'-> document search' when the lookup leaves the question to the normal document pipeline.
"""
import species_lookup

QUESTIONS = [
    # expected: a reference answer
    ("What rainfall does Shisham need?", True),
    ("What is the pH range of Neem?", True),
    ("What is the temperature range of Acacia nilotica?", True),
    ("Does Phoenix dactylifera tolerate salinity?", True),
    ("What are the growing conditions of Prosopis cineraria?", True),
    ("Compare the rainfall of neem and mango", True),
    ("Eucalyptus ko kitni barish chahiye?", True),          # several Eucalyptus species: it should ask which one
    # expected: left to the document search
    ("What does the guideline say about the salinity tolerance of Acacia nilotica?", False),
    ("Is Shisham suitable for Thatta?", False),
    ("Which trees have high salinity tolerance?", False),
    ("What is the soil EC in Thatta?", False),
    ("Tecomella undulata rainfall", False),                  # not in EcoCrop: the documents may know more
    ("Which zone is Thatta in?", False),
]


def main():
    wrong = 0
    for question, expect_reference in QUESTIONS:
        answer = species_lookup.lookup(question)
        got_reference = answer is not None
        flag = "ok " if got_reference == expect_reference else "WRONG"
        wrong += got_reference != expect_reference
        print("=" * 78)
        print(f"[{flag}] {question}")
        print(answer if answer else "-> document search")
    print("=" * 78)
    print("All as expected." if not wrong else f"{wrong} question(s) went the unexpected way: send me this output.")


if __name__ == "__main__":
    main()