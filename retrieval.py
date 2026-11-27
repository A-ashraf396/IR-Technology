"""Calculate TF-IDF, run the required searches, and accept user queries."""

import json
import math
from pathlib import Path

FOLDER = Path(__file__).parent
OUTPUT_FOLDER = FOLDER / "outputs"
INDEX_FILE = OUTPUT_FOLDER / "positional_index.json"
DOCUMENTS = [f"d{i}" for i in range(1, 11)]
PHRASES = ["machine learning", "data science"]


def load_index():
    """Load the positional index created by positional_index.py."""
    with INDEX_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_statistics(index):
    """Calculate TF, weighted TF, DF, IDF, TF-IDF and normalized TF-IDF."""
    terms = sorted(index)
    tf, weighted_tf, df, idf, tfidf = {}, {}, {}, {}, {}

    for term in terms:
        tf[term] = {}
        weighted_tf[term] = {}
        tfidf[term] = {}

        for doc in DOCUMENTS:
            count = len(index[term].get(doc, []))
            tf[term][doc] = count
            weighted_tf[term][doc] = 1 + math.log10(count) if count else 0

        df[term] = sum(tf[term][doc] > 0 for doc in DOCUMENTS)
        idf[term] = math.log10(len(DOCUMENTS) / df[term])

        for doc in DOCUMENTS:
            tfidf[term][doc] = weighted_tf[term][doc] * idf[term]

    # Calculate the length of each document's TF-IDF vector.
    lengths = {}
    for doc in DOCUMENTS:
        total = sum(tfidf[term][doc] ** 2 for term in terms)
        lengths[doc] = math.sqrt(total)

    # Normalize every TF-IDF value by its document's vector length.
    normalized = {}
    for term in terms:
        normalized[term] = {}
        for doc in DOCUMENTS:
            length = lengths[doc]
            normalized[term][doc] = tfidf[term][doc] / length if length else 0

    return {
        "terms": terms,
        "tf": tf,
        "weighted_tf": weighted_tf,
        "df": df,
        "idf": idf,
        "tfidf": tfidf,
        "lengths": lengths,
        "normalized": normalized,
    }


def find_phrase(index, phrase):
    """Return documents and starting positions where a phrase occurs."""
    words = phrase.lower().split()
    matches = {}

    if not words:
        return matches

    for doc in DOCUMENTS:
        starts = index.get(words[0], {}).get(doc, [])
        for start in starts:
            # Each next word must be exactly one position after the previous word.
            if all(
                start + offset in index.get(word, {}).get(doc, [])
                for offset, word in enumerate(words[1:], start=1)
            ):
                matches.setdefault(doc, []).append(start)

    return matches


def rank_results(matches, query_words, stats):
    """Calculate query weights, document similarity scores and ranking."""
    query_tf = {}
    for word in query_words:
        query_tf[word] = query_tf.get(word, 0) + 1

    weighted_tf = {}
    query_tfidf = {}
    for word, count in query_tf.items():
        weighted_tf[word] = 1 + math.log10(count)
        query_tfidf[word] = weighted_tf[word] * stats["idf"][word]

    query_length = math.sqrt(sum(weight ** 2 for weight in query_tfidf.values()))
    query_weights = {
        word: weight / query_length if query_length else 0
        for word, weight in query_tfidf.items()
    }

    # Similarity is the dot product of the normalized query and document vectors.
    scores = {}
    for doc in matches:
        scores[doc] = sum(
            query_weights[word] * stats["normalized"][word][doc]
            for word in query_weights
        )

    ranking = sorted(matches, key=lambda doc: scores[doc], reverse=True)
    return scores, ranking, query_length, weighted_tf, query_tfidf, query_weights


def add_matrix(lines, title, matrix, terms):
    """Add one calculation matrix to the report."""
    lines.append("\n" + title)
    lines.append(f"{'Term':<16}" + "".join(f"{doc:>10}" for doc in DOCUMENTS))

    for term in terms:
        values = "".join(f"{matrix[term][doc]:>10.4f}" for doc in DOCUMENTS)
        lines.append(f"{term:<16}{values}")


def add_search(lines, title, matches, query_words, stats, phrase_length=0):
    """Add matches, query weights, similarity scores and ranking to the report."""
    scores, ranking, length, weighted, tfidf, normalized = rank_results(
        matches, query_words, stats
    )
    lines.append("\n" + title)

    if phrase_length:
        lines.append("Document    Starting positions    Phrase token ranges")
        for doc, positions in matches.items():
            starts = ", ".join(map(str, positions))
            ranges = ", ".join(f"{p}-{p + phrase_length - 1}" for p in positions)
            lines.append(f"{doc:<12}{starts:<24}{ranges}")
        if not matches:
            lines.append("No matching documents")

    lines.append(f"Query vector length = {length:.6f}")
    lines.append("Query term       Weighted TF    Query TF-IDF    Normalized weight")
    for word in query_words:
        lines.append(
            f"{word:<16}{weighted[word]:>12.4f}"
            f"{tfidf[word]:>16.4f}{normalized[word]:>19.4f}"
        )

    lines.append("Matched document    Similarity")
    for doc in matches:
        lines.append(f"{doc:<20}{scores[doc]:.4f}")
    lines.append("Ranking: " + (" > ".join(ranking) if ranking else "No matches"))


def build_report(index, stats):
    """Prepare the required matrices and the four assigned query results."""
    lines = ["TECHNOLOGY - INFORMATION RETRIEVAL RESULTS", "N = 10; logarithms use base 10."]
    terms = stats["terms"]

    add_matrix(lines, "Raw TF Matrix", stats["tf"], terms)
    add_matrix(lines, "Weighted TF Matrix: 1 + log10(TF)", stats["weighted_tf"], terms)

    lines.append("\nDF and IDF")
    lines.append(f"{'Term':<16}{'DF':>8}{'IDF':>12}")
    for term in terms:
        lines.append(f"{term:<16}{stats['df'][term]:>8}{stats['idf'][term]:>12.4f}")

    add_matrix(lines, "TF-IDF Matrix", stats["tfidf"], terms)

    lines.append("\nDocument Vector Lengths")
    for doc in DOCUMENTS:
        lines.append(f"{doc:<12}{stats['lengths'][doc]:.4f}")

    add_matrix(lines, "Normalized TF-IDF Matrix", stats["normalized"], terms)
    lines.append("\nPHRASE AND BOOLEAN QUERIES")

    first = find_phrase(index, PHRASES[0])
    second = find_phrase(index, PHRASES[1])

    add_search(lines, f'Phrase: "{PHRASES[0]}"', first,
               PHRASES[0].split(), stats, phrase_length=2)
    add_search(lines, f'Phrase: "{PHRASES[1]}"', second,
               PHRASES[1].split(), stats, phrase_length=2)

    both = sorted(set(first) & set(second), key=lambda doc: int(doc[1:]))
    only_first = sorted(set(first) - set(second), key=lambda doc: int(doc[1:]))

    add_search(lines, "Boolean AND: machine learning AND data science",
               both, PHRASES[0].split() + PHRASES[1].split(), stats)
    add_search(lines, "Boolean AND NOT: machine learning AND NOT data science",
               only_first, PHRASES[0].split(), stats)

    return "\n".join(lines) + "\n"


def show_user_search(title, matches, query_words, stats):
    """Display the result of a search entered by the user."""
    scores, ranking, *_ = rank_results(matches, query_words, stats)
    print("\n" + title)

    if not matches:
        print("No matching documents.")
        return

    for doc in matches:
        print(f"{doc}: {scores[doc]:.4f}")
    print("Ranking: " + " > ".join(ranking))


def search_menu(index, stats):
    """Simple menu for term, phrase, AND and AND NOT searches."""
    while True:
        print("\nINFORMATION RETRIEVAL MENU")
        print("1. Search for a term")
        print("2. Search for a phrase")
        print("3. Boolean AND")
        print("4. Boolean AND NOT")
        print("5. Exit")
        choice = input("Choose an option: ").strip()

        if choice == "5":
            break

        if choice in ["1", "2"]:
            query = input("Enter your search: ").lower().strip()
            words = query.split()
            if not words or (choice == "1" and len(words) != 1):
                print("Please enter one word." if choice == "1" else "Enter a phrase.")
                continue
            if any(word not in stats["idf"] for word in words):
                print("A word is not in the dataset.")
                continue
            matches = find_phrase(index, query)
            show_user_search("Search: " + query, matches, words, stats)

        elif choice in ["3", "4"]:
            first = input("Enter the first term or phrase: ").lower().strip()
            second = input("Enter the second term or phrase: ").lower().strip()
            first_words, second_words = first.split(), second.split()
            words = first_words + second_words
            if not first_words or not second_words:
                print("Both searches are required.")
                continue
            if any(word not in stats["idf"] for word in words):
                print("A word is not in the dataset.")
                continue

            first_docs = set(find_phrase(index, first))
            second_docs = set(find_phrase(index, second))
            if choice == "3":
                matches = sorted(first_docs & second_docs, key=lambda doc: int(doc[1:]))
                show_user_search("Boolean AND", matches, words, stats)
            else:
                matches = sorted(first_docs - second_docs, key=lambda doc: int(doc[1:]))
                show_user_search("Boolean AND NOT", matches, first_words, stats)

        else:
            print("Choose a number from 1 to 5.")


def main():
    index = load_index()
    stats = calculate_statistics(index)
    report = build_report(index, stats)

    print(report)
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    (OUTPUT_FOLDER / "retrieval_results.txt").write_text(report, encoding="utf-8")
    print(f"Saved report to: {OUTPUT_FOLDER / 'retrieval_results.txt'}")

    search_menu(index, stats)


if __name__ == "__main__":
    main()
