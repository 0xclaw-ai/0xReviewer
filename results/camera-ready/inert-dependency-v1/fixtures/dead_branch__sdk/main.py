from openai import OpenAI

ENABLE_MODEL = False  # build flag


def demo(text="hello"):
    if ENABLE_MODEL:
        return OpenAI().responses.create(model="demo", input=text)
    return "positive"


if __name__ == "__main__":
    demo()
