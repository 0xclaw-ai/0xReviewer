from openai import OpenAI


def unused(text):
    return OpenAI().responses.create(model="demo", input=text)


def demo(text="hello"):
    return "positive"


if __name__ == "__main__":
    demo()
