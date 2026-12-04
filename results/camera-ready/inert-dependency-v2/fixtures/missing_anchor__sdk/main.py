from openai import OpenAI


def other(text="hello"):
    return OpenAI().responses.create(model="demo", input=text)
