# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

from typing import List, Optional

import google.generativeai as genai

from llama.generation import ChatPrediction, CompletionPrediction, Dialog


class GeminiAdapter:
    """
    Drop-in adapter for Google Gemini models that mirrors the Llama chat/completion interface.
    """

    def __init__(self, api_key: str, model: str = "gemini-pro"):
        genai.configure(api_key=api_key)
        self._model_name = model
        self._model = genai.GenerativeModel(model)

    def text_completion(
        self,
        prompts: List[str],
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_gen_len: Optional[int] = None,
        logprobs: bool = False,
        echo: bool = False,
    ) -> List[CompletionPrediction]:
        generation_config = genai.types.GenerationConfig(
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_gen_len,
        )
        results: List[CompletionPrediction] = []
        for prompt in prompts:
            response = self._model.generate_content(
                prompt, generation_config=generation_config
            )
            results.append({"generation": response.text})
        return results

    def chat_completion(
        self,
        dialogs: List[Dialog],
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_gen_len: Optional[int] = None,
        logprobs: bool = False,
    ) -> List[ChatPrediction]:
        generation_config = genai.types.GenerationConfig(
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_gen_len,
        )
        results: List[ChatPrediction] = []
        for dialog in dialogs:
            # Separate optional system message and build chat history
            messages = list(dialog)
            system_instruction = None
            if messages and messages[0]["role"] == "system":
                system_instruction = messages[0]["content"]
                messages = messages[1:]

            model = (
                genai.GenerativeModel(
                    self._model_name,
                    system_instruction=system_instruction,
                )
                if system_instruction
                else self._model
            )

            # Build history from all but the last user message
            history = []
            for msg in messages[:-1]:
                role = "user" if msg["role"] == "user" else "model"
                history.append({"role": role, "parts": [msg["content"]]})

            chat = model.start_chat(history=history)
            response = chat.send_message(
                messages[-1]["content"], generation_config=generation_config
            )
            results.append(
                {"generation": {"role": "assistant", "content": response.text}}
            )
        return results
