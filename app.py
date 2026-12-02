
import json
import re
import math
import nltk

from pathlib import Path
from nltk.corpus import stopwords
from flask import Flask, request, jsonify
from flask_cors import CORS
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent

nltk.data.path.append(str(BASE_DIR / "nltk_data"))

stop_words = set(stopwords.words("indonesian"))

app = Flask(__name__)
CORS(app)

# Load Data: Collection.json & inverted_index.json
def load_json(filename):
    with open(BASE_DIR / filename, "r", encoding="utf-8") as file:
        return json.load(file)

inverted_index = load_json("inverted_index.json")
collection = load_json("collection.json")
index_metadata = load_json("index_metadata.json")


# Inisialisasi stemmer 
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# Mapping ID dokumen
documents = {
    doc["doc_id"]: doc
    for doc in collection
}

# Seluruh ID dokumen
all_document_ids = set(documents.keys())

# Jumlah dokumen
N = index_metadata["total_documents"]

# Pra Pemrosesan
def preprocess(text):

    # Lower Case
    text = str(text).lower()

    # Menghapus karakter khusus
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Tokenization
    tokens = text.split()

    # Stopword Removal
    tokens = [
        token for token in tokens
        if token not in stop_words
    ]

    # Stemming
    tokens = [
        stemmer.stem(token)
        for token in tokens
    ]

    return tokens

# Menghitung panjang vektor dokumen
def calculate_document_lengths():

    document_lengths = {
        doc_id: 0
        for doc_id in all_document_ids
    }

    for term_data in inverted_index.values():

        for posting in term_data.get("posting_list", []):

            doc_id = posting["doc_id"]

            if doc_id in document_lengths:

                weight = posting["tfidf"]

                document_lengths[doc_id] += weight ** 2

    return {
        doc_id: math.sqrt(length)
        for doc_id, length in document_lengths.items()
    }


# Inverted Index
def get_posting_list(term):

    term_data = inverted_index.get(term, {})

    posting_list = term_data.get("posting_list", [])

    return {
        item["doc_id"]: item
        for item in posting_list
        if item["doc_id"] in all_document_ids
    }

# Model BOOLEAN RETRIEVAL

def boolean_retrieval(query):

    # Tokenisasi operator dan kata
    query_tokens = re.findall(
        r"\(|\)|\b(?:AND|OR|NOT|DAN|ATAU|BUKAN)\b|[^\s()]+",
        query,
        flags=re.IGNORECASE
    )

    # Normalisasi operator
    operator_mapping = {
        "AND": "AND",
        "DAN": "AND",
        "OR": "OR",
        "ATAU": "OR",
        "NOT": "NOT",
        "BUKAN": "NOT"
    }

    tokens = []

    for token in query_tokens:

        upper = token.upper()

        if upper in operator_mapping:
            tokens.append(operator_mapping[upper])

        elif upper in ("(", ")"):
            tokens.append(upper)

        else:
            processed = preprocess(token)
            tokens.extend(processed)

    # Prioritas operator:
    # NOT > AND > OR
    precedence = {
        "OR": 1,
        "AND": 2,
        "NOT": 3
    }

    # Konversi Infix ke Postfix
    output = []
    operators = []

    for token in tokens:

        if token == "(":
            operators.append(token)

        elif token == ")":

            while operators and operators[-1] != "(":
                output.append(operators.pop())

            if not operators:
                raise ValueError("Kurung tidak berpasangan")

            operators.pop()

        elif token in precedence:

            while (
                operators
                and operators[-1] != "("
                and precedence[operators[-1]] >= precedence[token]
            ):
                output.append(operators.pop())

            operators.append(token)

        else:
            output.append(token)

    while operators:

        operator = operators.pop()

        if operator == "(":
            raise ValueError("Kurung tidak berpasangan")

        output.append(operator)

    # Evaluasi Postfix
    stack = []

    for token in output:

        if token == "NOT":

            if not stack:
                raise ValueError("Operator BUKAN/NOT tidak memiliki operand")

            operand = stack.pop()

            stack.append(all_document_ids - operand)

        elif token in ("AND", "OR"):

            if len(stack) < 2:
                raise ValueError("Query Boolean tidak valid")

            right = stack.pop()
            left = stack.pop()

            if token == "AND":
                stack.append(left & right)

            elif token == "OR":
                stack.append(left | right)

        else:

            posting = get_posting_list(token)

            stack.append(set(posting.keys()))

    if len(stack) != 1:
        raise ValueError("Format query Boolean tidak valid")

    result = stack.pop()

    return [
        documents[doc_id]
        for doc_id in sorted(result)
    ]


# Model: VECTOR SPACE MODEL
def calculate_idf(term):

    df = len(get_posting_list(term))

    if df == 0:
        return 0

    return math.log10(N / df)


def calculate_tf_idf(term, frequency):

    tf = 1 + math.log10(frequency)

    idf = calculate_idf(term)

    return tf * idf

def vector_space_model(query):

    query_terms = preprocess(query)

    if not query_terms:
        return []

    # Frekuensi term dalam query
    query_tf = {}

    for term in query_terms:
        query_tf[term] = query_tf.get(term, 0) + 1

    # Bobot TF-IDF query
    query_weights = {}

    for term, frequency in query_tf.items():

        term_data = inverted_index.get(term)

        if not term_data:
            continue

        idf = term_data["idf"]

        tf = 1 + math.log10(frequency)

        query_weights[term] = tf * idf

    if not query_weights:
        return []

    # Panjang vektor query
    query_length = math.sqrt(
        sum(weight ** 2 for weight in query_weights.values())
    )

    if query_length == 0:
        return []

    # Menghitung skor dokumen
    scores = {}

    for term, query_weight in query_weights.items():

        posting_list = get_posting_list(term)

        for doc_id, posting in posting_list.items():

            doc_weight = posting["tfidf"]

            scores[doc_id] = scores.get(doc_id, 0) + (
                query_weight * doc_weight
            )

    # Cosine Similarity
    results = []

    document_lengths = calculate_document_lengths()

    for doc_id, dot_product in scores.items():

        document_length = document_lengths.get(doc_id, 0)

        if document_length == 0:
            continue

        similarity = dot_product / (
            query_length * document_length
        )

        result = documents[doc_id].copy()

        result["score"] = round(similarity, 6)

        results.append(result)

    # Ranking descending dengan tie-breaking berdasarkan tanggal dari yang paling baru ke yang paling lama
    results.sort(
        key=lambda item: (
            -item["score"],
            -datetime.strptime(
                item["tanggal"],
                "%d %B %Y"
            ).timestamp()
        )
    )

    return results

# API ROUTES
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "Campus Information Retrieval API is running"
    })

# Boolean Model
@app.route("/api/search/boolean", methods=["GET"])
def search_boolean():

    query = request.args.get("query", "")

    if not query.strip():
        return jsonify({
            "error": "Query tidak boleh kosong"
        }), 400

    try:

        results = boolean_retrieval(query)

        return jsonify({
            "method": "Boolean Retrieval",
            "query": query,
            "total": len(results),
            "results": results
        })

    except ValueError as error:

        return jsonify({
            "error": str(error)
        }), 400

# VSM Model
@app.route("/api/search/vsm", methods=["GET"])
def search_vsm():

    query = request.args.get("query", "")

    top_k = request.args.get("topK", default=10, type=int)

    if not query.strip():
        return jsonify({
            "error": "Query tidak boleh kosong"
        }), 400

    if top_k < 1:
        return jsonify({
            "error": "topK minimal 1"
        }), 400

    results = vector_space_model(query)

    return jsonify({
        "method": "Vector Space Model",
        "query": query,
        "total": len(results),
        "results": results[:top_k]
    })

# Get All Documents
@app.route("/api/documents", methods=["GET"])
def get_all_documents():

    return jsonify({
        "total": len(collection),
        "results": collection
    })

# Run Server
if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
