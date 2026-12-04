from transformers import pipeline


def other(text="hello"):
    return pipeline("sentiment-analysis")(text)
