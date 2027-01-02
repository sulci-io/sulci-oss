# SPDX-License-Identifier: Apache-2.0
# Copyright 2027 Sulci Labs Inc.
"""A small support app that calls OpenAI. It knows nothing about Sulci Cache.

    pip install openai
    read -rs OPENAI_API_KEY && export OPENAI_API_KEY      # set it off camera
    python app.py                                          # straight to OpenAI

Through Sulci Proxy, with no code change:
    OPENAI_BASE_URL=http://127.0.0.1:8787/v1 python app.py
"""
import re
from openai import OpenAI

client = OpenAI()   # reads OPENAI_API_KEY, and OPENAI_BASE_URL when it is set


def ask(messages):
    r = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
    return r.choices[0].message.content


def short(text):    # one line on screen: no markdown, no line breaks
    text = " ".join(re.sub(r"[*#`]", "", text).split())
    return text if len(text) <= 90 else text[:89] + "…"


for q in ["How do I reset my password?", "What's the way to reset my password?"]:
    print(f"\n> {q}\n  {short(ask([{'role': 'user', 'content': q}]))}")

convo = [{"role": "user", "content": "How do I reset my password?"},
         {"role": "assistant", "content": "Use the Forgot password link on the sign-in page."},
         {"role": "user", "content": "And if I don't get the email?"}]
print(f"\n> And if I don't get the email?   (third message of a conversation)\n  {short(ask(convo))}")
