from transformers import pipeline


def run(text):
    return pipeline("sentiment-analysis")(text)
