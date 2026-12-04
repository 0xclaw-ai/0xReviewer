from transformers import pipeline


def demo(text="hello"):
    return pipeline("sentiment-analysis")(text)


if __name__ == "__main__":
    demo()
