
import re
from collections import Counter


# ==========================================
# 1. LOAD FILES
# ==========================================

def load_text(file_name):
    try:
        with open(file_name, "r", encoding="utf-8") as file:
            return file.read()

    except FileNotFoundError:
        print("Error: File not found!")
        return ""

    except OSError:
        print("Error: Cannot open file!")
        return ""


def load_words(file_name):
    try:
        with open(file_name, "r", encoding="utf-8") as file:
            return set(
                line.strip().lower()
                for line in file
                if line.strip()
            )

    except FileNotFoundError:
        print("Warning:", file_name, "not found!")
        return set()


# ==========================================
# 2. GET WORDS AND NUMBERS
# ==========================================

def get_words(text):
    pattern = r"[a-zA-Z]+(?:'[a-zA-Z]+)?"
    return re.findall(pattern, text.lower())


def get_numbers(text):
    return re.findall(r"\b\d+(?:\.\d+)?\b", text)


# ==========================================
# 3. SMART SENTENCE SEGMENTATION
# ==========================================

def split_sentences(text):

    abbreviations = [
        "Dr.", "Mr.", "Mrs.", "Ms.",
        "Prof.", "Sr.", "Jr.",
        "e.g.", "i.e.", "U.S.", "etc."
    ]

    # Protect abbreviations
    for abbreviation in abbreviations:

        protected = abbreviation.replace(".", "<DOT>")

        text = re.sub(
            re.escape(abbreviation),
            protected,
            text,
            flags=re.IGNORECASE
        )

    # Protect decimal numbers
    text = re.sub(
        r"(?<=\d)\.(?=\d)",
        "<DOT>",
        text
    )

    # Treat ellipses as sentence-ending punctuation
    text = text.replace("...", ".")
    text = text.replace("…", ".")

    # Split sentences
    parts = re.split(r"[.!?]+", text)

    sentences = []

    for part in parts:

        part = part.replace("<DOT>", ".")
        part = part.strip()

        if part:
            sentences.append(part)

    return sentences


# ==========================================
# 4. BASIC TEXT STATISTICS
# ==========================================

def total_words(words):
    return len(words)


def unique_words(words):
    return len(set(words))


def average_word_length(words):

    if not words:
        return 0

    total = sum(len(word.replace("'", "")) for word in words)

    return total / len(words)


def frequent_words(words):
    return Counter(words).most_common(10)


def longest_word(words):

    if not words:
        return ""

    return max(words, key=len)


def shortest_word(words):

    if not words:
        return ""

    return min(words, key=len)


# ==========================================
# 5. SYLLABLE COUNTER
# ==========================================

def count_syllables(word):

    word = word.lower()
    word = re.sub(r"[^a-z]", "", word)

    if not word:
        return 0

    vowels = "aeiouy"

    count = 0
    previous_vowel = False

    # Count groups of vowels
    for letter in word:

        if letter in vowels:

            if not previous_vowel:
                count += 1

            previous_vowel = True

        else:
            previous_vowel = False

    # Remove silent final e, except final -le
    if word.endswith("e") and not word.endswith("le") and count > 1:
        count -= 1

    return max(1, count)


def total_syllables(words):

    total = 0

    for word in words:
        total += count_syllables(word)

    return total


# ==========================================
# 6. READABILITY SCORES
# ==========================================

def flesch_reading_ease(words, sentences, syllables):

    if not words or not sentences:
        return 0

    score = (
        206.835
        - 1.015 * (len(words) / len(sentences))
        - 84.6 * (syllables / len(words))
    )

    return score


def flesch_kincaid_grade(words, sentences, syllables):

    if not words or not sentences:
        return 0

    grade = (
        0.39 * (len(words) / len(sentences))
        + 11.8 * (syllables / len(words))
        - 15.59
    )

    return grade


def readability_level(score):

    if score >= 90:
        return "Very Easy"

    elif score >= 80:
        return "Easy"

    elif score >= 70:
        return "Fairly Easy"

    elif score >= 60:
        return "Standard"

    elif score >= 50:
        return "Fairly Difficult"

    elif score >= 30:
        return "Difficult"

    else:
        return "Very Difficult"


# ==========================================
# 7. KEYWORD EXTRACTION
# ==========================================

def get_keywords(words, stopwords):

    useful_words = []

    for word in words:

        if word not in stopwords and len(word) > 1:
            useful_words.append(word)

    return Counter(useful_words).most_common(10)


# ==========================================
# 8. N-GRAM EXTRACTION
# ==========================================

def get_ngrams(words, n, stopwords):

    phrases = []

    for i in range(len(words) - n + 1):

        group = words[i:i + n]

        # Ignore phrases made entirely of stopwords
        if not all(word in stopwords for word in group):

            phrase = " ".join(group)
            phrases.append(phrase)

    counts = Counter(phrases)

    result = []

    for phrase, count in counts.most_common(10):

        if count >= 2:
            result.append((phrase, count))

    return result


# ==========================================
# 9. NEGATION-AWARE SENTIMENT ANALYSIS
# ==========================================

def analyze_sentiment(words, positive, negative):

    negations = {"not", "never", "no", "hardly"}

    positive_signals = []
    negative_signals = []

    score = 0

    for i, word in enumerate(words):

        if word in positive:
            value = 1

        elif word in negative:
            value = -1

        else:
            continue

        # Check the previous two words
        previous_words = words[max(0, i - 2):i]

        negated = any(
            previous in negations
            for previous in previous_words
        )

        if negated:

            value = -value

            phrase = " ".join(
                words[max(0, i - 2):i + 1]
            )

        else:
            phrase = word

        score += value

        signal = (
            '"' + phrase + '" (' +
            ("+" if value > 0 else "") +
            str(value) + ')'
        )

        if value > 0:
            positive_signals.append(signal)

        else:
            negative_signals.append(signal)

    if score > 0:
        mood = "POSITIVE"

    elif score < 0:
        mood = "NEGATIVE"

    else:
        mood = "NEUTRAL"

    return positive_signals, negative_signals, score, mood


# ==========================================
# 10. KEYWORD IN CONTEXT (KWIC)
# ==========================================

def keyword_context(words, target):

    results = []

    for i in range(len(words)):

        if words[i] == target.lower():

            start = max(0, i - 4)
            end = min(len(words), i + 5)

            context = " ".join(words[start:end])

            results.append(context)

    return results


# ==========================================
# 11. CREATE ANALYSIS REPORT
# ==========================================

def create_report(
    text,
    file_name,
    words,
    sentences,
    stopwords,
    positive,
    negative
):

    characters = len(text)

    no_spaces = len(re.sub(r"\s", "", text))

    numbers = get_numbers(text)

    word_count = len(words)

    unique_count = unique_words(words)

    syllables = total_syllables(words)

    if word_count > 0:
        ttr = unique_count / word_count * 100
    else:
        ttr = 0

    if sentences:
        average_sentence = word_count / len(sentences)
    else:
        average_sentence = 0

    ease = flesch_reading_ease(
        words, sentences, syllables
    )

    grade = flesch_kincaid_grade(
        words, sentences, syllables
    )

    keywords = get_keywords(words, stopwords)

    bigrams = get_ngrams(words, 2, stopwords)

    trigrams = get_ngrams(words, 3, stopwords)

    pos, neg, sentiment_score, mood = analyze_sentiment(
        words, positive, negative
    )

    report = []

    report.append("======================================")
    report.append("          TEXT ANALYSIS REPORT")
    report.append("======================================")

    report.append("")
    report.append("Source File: " + file_name)

    report.append("")
    report.append("--- 1. STRUCTURAL METRICS ---")

    report.append("Characters (with spaces): " + str(characters))

    report.append("Characters (no spaces): " + str(no_spaces))

    report.append("Alphabetic Words: " + str(word_count))

    report.append(
        "Numeric Tokens: " +
        str(len(numbers)) + " " + str(numbers)
    )

    report.append("Sentences: " + str(len(sentences)))

    report.append(
        "Average Sentence Length: " +
        format(average_sentence, ".2f")
    )

    report.append("")
    report.append("--- 2. READABILITY & VOCABULARY ---")

    report.append("Estimated Syllables: " + str(syllables))

    report.append(
        "Flesch Reading Ease: " + format(ease, ".2f") +
        " / 100 (" + readability_level(ease) + ")"
    )

    report.append(
        "Flesch-Kincaid Grade: " + format(grade, ".2f")
    )

    report.append("Unique Words: " + str(unique_count))

    report.append(
        "Vocabulary Richness (TTR): " +
        format(ttr, ".2f") + "%"
    )

    report.append("")
    report.append("--- 3. TOP KEYWORDS & PHRASES ---")

    report.append("Top Words: " + str(keywords))

    report.append("Top 2-Grams: " + str(bigrams))

    report.append("Top 3-Grams: " + str(trigrams))

    report.append("")
    report.append("--- 4. SENTIMENT & TONE ANALYSIS ---")

    report.append("Positive Signals: " + str(pos))

    report.append("Negative Signals: " + str(neg))

    report.append("Net Sentiment Score: " + str(sentiment_score))

    report.append("Overall Mood: " + mood)

    report.append("")
    report.append("======================================")
    report.append("             END OF REPORT")
    report.append("======================================")

    return "\n".join(report)


# ==========================================
# 12. MAIN PROGRAM
# ==========================================

def main():

    print("\n======================================")
    print("             TEXT ANALYZER")
    print("======================================")

    print("1. Enter text manually")
    print("2. Read text from file")

    mode = input("\nChoose input method: ").strip()

    file_name = "Manual Input"

    # Manual text input
    if mode == "1":

        print("\nEnter your text below.")
        print("Type END on a new line when finished.")
        print("--------------------------------------")

        lines = []

        while True:

            line = input()

            if line.strip().upper() == "END":
                break

            lines.append(line)

        text = "\n".join(lines)

    # Read text from file
    elif mode == "2":

        file_name = input("Enter text file path: ").strip()

        text = load_text(file_name)

    else:

        print("Invalid choice!")
        return

    if not text.strip():

        print("No text to analyze!")
        return

    # Load word dictionaries
    stopwords = load_words("stopwords.txt")

    positive = load_words("positive.txt")

    negative = load_words("negative.txt")

    # Prepare text
    words = get_words(text)

    sentences = split_sentences(text)

    print("\nText loaded successfully!")

    print("Total words:", len(words))

    print("Total sentences:", len(sentences))

    # Main menu
    while True:

        print("\n======================================")
        print("              MAIN MENU")
        print("======================================")

        print("1. Total word count")
        print("2. Unique word count")
        print("3. Average word length")
        print("4. Sentence count")
        print("5. Most frequent words")
        print("6. Longest word")
        print("7. Shortest word")
        print("8. Keyword in Context (KWIC)")
        print("9. Full text analysis")
        print("0. Exit")

        choice = input("\nChoose an option: ").strip()

        if choice == "1":

            print("\nTotal words:", total_words(words))

        elif choice == "2":

            print("\nUnique words:", unique_words(words))

        elif choice == "3":

            print(
                "\nAverage word length:",
                format(average_word_length(words), ".2f")
            )

        elif choice == "4":

            print("\nSentence count:", len(sentences))

            for i, sentence in enumerate(sentences, start=1):
                print(str(i) + ".", sentence)

        elif choice == "5":

            print("\nMost frequent words:")

            for word, count in frequent_words(words):
                print(word, "-", count)

        elif choice == "6":

            print("\nLongest word:", longest_word(words))

        elif choice == "7":

            print("\nShortest word:", shortest_word(words))

        elif choice == "8":

            target = input("\nEnter a word to search: ").strip()

            results = keyword_context(words, target)

            if results:

                print("\nKeyword in Context:")

                for i, result in enumerate(results, start=1):
                    print(str(i) + ".", result)

            else:

                print("Word not found!")

        elif choice == "9":

            report = create_report(
                text,
                file_name,
                words,
                sentences,
                stopwords,
                positive,
                negative
            )

            print("\n" + report)

            with open(
                "analysis_report.txt",
                "w",
                encoding="utf-8"
            ) as file:

                file.write(report)

            print("\nReport saved successfully!")
            print("File: analysis_report.txt")

        elif choice == "0":

            print("\nProgram closed. Goodbye!")

            break

        else:

            print("\nInvalid choice! Enter a number from 0 to 9.")


# ==========================================
# START PROGRAM
# ==========================================

if __name__ == "__main__":
    main()

