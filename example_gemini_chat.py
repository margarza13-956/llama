# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

import os
from typing import List, Optional

import fire

from llama import Dialog, GeminiAdapter


def main(
    temperature: float = 0.6,
    top_p: float = 0.9,
    max_gen_len: Optional[int] = None,
    model: str = "gemini-pro",
):
    """
    Chat completion example using Google Gemini via the GeminiAdapter.

    Args:
        temperature (float): Sampling temperature. Defaults to 0.6.
        top_p (float): Top-p nucleus sampling threshold. Defaults to 0.9.
        max_gen_len (int, optional): Maximum tokens to generate. Defaults to None.
        model (str): Gemini model name. Defaults to "gemini-pro".
    """
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise ValueError("Set the GEMINI_API_KEY environment variable before running.")

    generator = GeminiAdapter(api_key=api_key, model=model)

    dialogs: List[Dialog] = [
        [{"role": "user", "content": "what is the recipe of mayonnaise?"}],
        [
            {"role": "user", "content": "I am going to Paris, what should I see?"},
            {
                "role": "assistant",
                "content": "Paris is known for the Eiffel Tower, the Louvre, and Notre-Dame Cathedral.",
            },
            {"role": "user", "content": "What is so great about the Eiffel Tower?"},
        ],
        [
            {"role": "system", "content": "Always answer with Haiku"},
            {"role": "user", "content": "I am going to Paris, what should I see?"},
        ],
        [
            {"role": "system", "content": "Always answer with emojis"},
            {"role": "user", "content": "How to go from Beijing to NY?"},
        ],
    ]

    results = generator.chat_completion(
        dialogs,
        max_gen_len=max_gen_len,
        temperature=temperature,
        top_p=top_p,
    )

    for dialog, result in zip(dialogs, results):
        for msg in dialog:
            print(f"{msg['role'].capitalize()}: {msg['content']}\n")
        print(
            f"> {result['generation']['role'].capitalize()}: {result['generation']['content']}"
        )
        print("\n==================================\n")


if __name__ == "__main__":
    fire.Fire(main)
