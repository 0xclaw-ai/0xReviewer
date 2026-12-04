from transformers import pipeline

ENABLE_MODEL = False  # build flag


def demo(text="hello"):
    if ENABLE_MODEL:
        return pipeline("sentiment-analysis")(text)
    return "positive"


if __name__ == "__main__":
    demo()
