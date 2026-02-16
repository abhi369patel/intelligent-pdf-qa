import torch


def build_rag_chain(vectorstore, tokenizer, model):

    def ask_question(question: str):

        docs = vectorstore.similarity_search(question, k=2)

        context = "\n\n".join([doc.page_content[:800] for doc in docs])

        prompt = f"""
You are an intelligent document assistant.

Use ONLY the provided context to answer the question.
If the answer is not in the context, say:
"Answer not found in the document."

Context:
{context}

Question:
{question}

Answer:
"""

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=80,   # reduced for speed
                do_sample=False
            )

        full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Remove prompt from output
        answer = full_output[len(prompt):].strip()

        return {
            "result": answer,
            "source_documents": docs
        }

    return ask_question
