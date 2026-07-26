import os
from threading import Thread

import torch
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, TextStreamer

from local_embedding import LocalEmbedding
from pdf_reader import PdfReader


class AiModel():

    def __init__(self, model_name="Qwen/Qwen2.5-3B-Instruct"):
        '''
            Load the model and tokenizer.
        '''
        self.model_name = model_name
        print("Checking setup...")
        self.hugging_face_auth()
        self.hardware_check()
        print("Loading model...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code = True)
        self.model = AutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path=self.model_name, torch_dtype="auto", device_map="auto")
    

    def hardware_check(self):
        '''
            Show whether CUDA is available.
        '''
        if torch.cuda.is_available():
            print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        else:
            print("No GPU detected.")
    

    def hugging_face_auth(self):
        '''
            Log in to Hugging Face if a token is set.
        '''
        token = os.environ.get("HF_TOKEN")

        print("Logging in to Hugging Face...")
        login(token=token)
        print("Login done.")


    def ask_a_question(self, prompt="Hello there!"):
        '''
            Ask the model a simple question.
        '''
        messages = [{"role": "user", "content": prompt}]
        formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)

        streamer = TextStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

        self.model.generate(**inputs, max_new_tokens=1000, streamer=streamer)
    
    def ask_a_question_from_pdf(self, pdf_path, prompt="tell me what is this pdf about"):
        '''
            Ask a question using the PDF as context.
        '''
        reader = PdfReader(pdf_path)
        paragraphs = reader.get_paragraphs()
        
        embedding = LocalEmbedding()
        embedding.build_index(paragraphs)

        relevant_text = embedding.get_context(prompt, 10)

        full_prompt = self.full_prompt_for_rag(relevant_text=relevant_text, question=prompt)
        messages = [{"role": "user", "content": full_prompt}]
        formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)

        streamer = TextStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

        self.model.generate(**inputs, max_new_tokens=1000, streamer=streamer)


    def ask_a_question_from_pdf_stream(self, pdf_path: str, prompt: str = "tell me what is this pdf about", local_embedding=None):
        '''
            Stream the answer for a PDF question.
        '''
        if local_embedding is None:
            reader = PdfReader(pdf_path)
            paragraphs = reader.get_paragraphs()
            local_embedding = LocalEmbedding()
            local_embedding.build_index(paragraphs)

        relevant_text = local_embedding.get_context(prompt, k=10)
        full_prompt = self.full_prompt_for_rag(
            relevant_text=relevant_text,
            question=prompt,
        )
        messages = [{"role": "user", "content": full_prompt}]
        formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)

        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=30.0
        )

        thread = Thread(
            target=self.model.generate,
            kwargs=dict(**inputs, max_new_tokens=1000, streamer=streamer),
            daemon=True,
        )
        thread.start()

        for chunk in streamer:
            yield chunk

        thread.join()


    def full_prompt_for_rag(self, relevant_text, question):
        '''
            Build the prompt used for PDF answers.
        '''
        return f"""
            <|system|>
                Answer only from the document text.
                If the answer is not there, say "The document does not contain information on this topic."

                Document Text:
                ---
                    {relevant_text}
                ---
            <|end|>
            |user|>
                Question: {question}
            <|end|>
            <|assistant|>
                Answer:
    """


#new_ai_model = AiModel()
#new_ai_model.ask_a_question_from_pdf("./pdfs/2025-q1-earnings-transcript.pdf")