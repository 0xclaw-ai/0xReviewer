from openai import OpenAI


def demo(text="hello"):
    OpenAI().responses.create(model="demo", input=text)
    return "positive"


if __name__ == "__main__":
    demo()
