"""Local ML ticket triage with confidence-aware tool routing."""
import argparse
import math
import re
from collections import Counter

TRAINING = {
    "billing": ["I was charged twice for my invoice", "refund my payment please",
        "my subscription billing amount is wrong", "I need a receipt for this charge",
        "credit card payment failed", "cancel my subscription and refund the fee"],
    "access": ["I cannot log into my account", "reset my forgotten password",
        "my login code is not working", "locked out of my account",
        "two factor authentication code expired", "I cannot sign in with my password"],
    "technical": ["the application crashes on startup", "the dashboard shows a server error",
        "the API endpoint returns an error", "the app freezes when I upload a file",
        "the website is slow and timing out", "the software crashes during export"],
}

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

class NaiveBayes:
    """Multinomial naive Bayes with Laplace smoothing."""
    def fit(self, examples):
        self.counts = {}
        self.vocabulary = set()
        for label, texts in examples.items():
            words = Counter(word for text in texts for word in tokenize(text))
            self.counts[label] = (len(texts), words, sum(words.values()))
            self.vocabulary.update(words)
        self.documents = sum(item[0] for item in self.counts.values())
        return self

    def predict(self, text):
        words = Counter(w for w in tokenize(text) if w in self.vocabulary)
        if not words:
            return "review", 0.0
        scores = {}
        for label, (docs, counts, total) in self.counts.items():
            score = math.log(docs / self.documents)
            denominator = total + len(self.vocabulary)
            for word, frequency in words.items():
                score += frequency * math.log((counts[word] + 1) / denominator)
            scores[label] = score
        best = max(scores, key=scores.get)
        confidence = 1 / sum(math.exp(s - scores[best]) for s in scores.values())
        return best, confidence

def billing_tool(ticket):
    return "Queue for billing support to review charges or refunds."

def access_tool(ticket):
    return "Queue for account support to verify the sign-in issue."

def technical_tool(ticket):
    return "Queue for engineering to investigate the reported fault."

TOOLS = {"billing": billing_tool, "access": access_tool, "technical": technical_tool}

def triage(ticket, model, threshold=0.65):
    label, confidence = model.predict(ticket)
    if confidence < threshold or label not in TOOLS:
        return {"route": "review", "confidence": round(confidence, 3),
                "action": "Send to a human reviewer."}
    return {"route": label, "confidence": round(confidence, 3),
            "action": TOOLS[label](ticket)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticket", nargs="?", help="Support ticket text")
    args = parser.parse_args()
    model = NaiveBayes().fit(TRAINING)
    tickets = [args.ticket] if args.ticket else ["Please refund my payment",
        "I forgot my password", "The API crashes on startup", "Unclear request"]
    for ticket in tickets:
        print(f"{ticket!r} -> {triage(ticket, model)}")

if __name__ == "__main__":
    main()
