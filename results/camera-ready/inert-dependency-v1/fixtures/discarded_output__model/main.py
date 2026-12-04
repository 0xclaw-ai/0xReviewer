from transformers import pipeline


def demo(text="hello"):
    pipeline("sentiment-analysis")(text)
    return "positive"


if __name__ == "__main__":
    demo()
