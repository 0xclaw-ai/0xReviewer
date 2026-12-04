from openai import OpenAI


def run(text):
    return OpenAI().responses.create(model="demo", input=text)
