from transformers import pipeline


def unused(text):
    return pipeline("sentiment-analysis")(text)


def demo(text="hello"):
    return "positive"


if __name__ == "__main__":
    demo()
